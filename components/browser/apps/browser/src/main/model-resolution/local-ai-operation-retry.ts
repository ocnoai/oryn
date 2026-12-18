import { randomUUID } from 'node:crypto';

import type { ResolvedModelRef } from '@ocno/oryn-protocol';
import type {
  LocalAIOperationStatus,
  LocalAIRetryAttempt,
  TrustedLocalAIOperation,
  TrustedLocalAIRetryChooser,
} from '../../shared/ipc';
import { modelIdentityKey } from '../../shared/model-identity';
import type { BrowserCallerContext } from '../browser-caller-context';
import type { BrowserModelRequestOptions } from './browser-model-sessions';
import { validateModelRequest } from './model-request';
import { toPrompt } from './permission-prompt-coordinator';
import type { ModelResolutionResult } from './types';

type Owner = Pick<BrowserCallerContext, 'documentId' | 'webContentsId' | 'tabId'>;
type RetryOwner = Owner & Pick<BrowserCallerContext, 'origin'>;
type Choice = NonNullable<BrowserModelRequestOptions['trustedChoice']>;
export type OperationAttempt = { id: string; attempt: number };

interface Operation {
  id: string;
  websiteId: string;
  owner: RetryOwner;
  sourceWindowId: number;
  requestKey: string;
  role: string;
  attempt: number;
  status: LocalAIOperationStatus | 'running';
  available: boolean;
  selecting: boolean;
  resolution?: ModelResolutionResult;
  choice?: Choice;
  jobIds: Set<string>;
}

export class LocalAIOperationRetry {
  private readonly operations = new Map<string, Operation>();
  private readonly nextChoices = new Map<string, Choice>();

  constructor(
    private readonly hasAuthority: (owner: Owner) => boolean,
    private readonly changed: () => void,
  ) {}

  beginRequest(owner: BrowserCallerContext, request: unknown, stamp: unknown, sourceWindowId: number) {
    if (stamp === undefined && this.nextChoices.size === 0) return {};
    const validated = validateModelRequest(request);
    const key = requestKey(owner.origin, validated);
    if (stamp === undefined) return { trustedChoice: this.takeNextChoice(key) };
    if (!isAttempt(stamp)) throw new Error('OPERATION_RETRY_UNAVAILABLE');
    let operation = this.find(owner, stamp.id);
    if (!operation && stamp.attempt === 0) {
      if ([...this.operations.values()].filter((item) => item.available && sameOwner(item.owner, owner)).length >= 16)
        throw new Error('OPERATION_RETRY_UNAVAILABLE');
      if (this.operations.size >= 128) {
        const oldest = [...this.operations.values()].find((item) => item.status !== 'running');
        if (!oldest) throw new Error('OPERATION_RETRY_UNAVAILABLE');
        this.operations.delete(oldest.id);
      }
      operation = {
        id: randomUUID(),
        websiteId: stamp.id,
        owner: {
          tabId: owner.tabId,
          webContentsId: owner.webContentsId,
          documentId: owner.documentId,
          origin: owner.origin,
        },
        sourceWindowId,
        requestKey: key,
        role: validated.role,
        attempt: 0,
        status: 'running',
        available: true,
        selecting: false,
        choice: this.takeNextChoice(key),
        jobIds: new Set(),
      };
      this.operations.set(operation.id, operation);
    }
    if (
      !operation || !operation.available || operation.selecting ||
      operation.attempt !== stamp.attempt || operation.status !== 'running' ||
      operation.requestKey !== key
    ) throw new Error('OPERATION_RETRY_UNAVAILABLE');
    const current = operation;
    return {
      trustedChoice: current.choice,
      retry: { id: current.id, attempt: stamp.attempt },
      onResolved: (resolution: ModelResolutionResult) => {
        if (current.attempt !== stamp.attempt) return;
        current.resolution = resolution;
        this.changed();
      },
    };
  }

  finish(owner: Owner, stamp: unknown, status: unknown): void {
    if (!isAttempt(stamp) || (status !== 'completed' && status !== 'failed' && status !== 'cancelled'))
      return;
    const operation = this.find(owner, stamp.id);
    if (!operation || operation.attempt !== stamp.attempt || operation.status !== 'running') return;
    operation.status = status;
    this.changed();
  }

  release(owner: Owner, id?: unknown): void {
    let changed = false;
    for (const operation of this.operations.values()) {
      if (operation.available && sameOwner(operation.owner, owner) &&
          (id === undefined || operation.websiteId === id)) {
        operation.available = false;
        operation.choice = undefined;
        if (operation.status === 'running') operation.status = 'cancelled';
        changed = true;
      }
    }
    if (changed) this.changed();
  }

  assertActive(attempt: OperationAttempt): void {
    const operation = this.operations.get(attempt.id);
    if (!operation || !operation.available || operation.attempt !== attempt.attempt ||
        operation.selecting || operation.status !== 'running')
      throw new Error('OPERATION_RETRY_UNAVAILABLE');
  }

  addJob(attempt: OperationAttempt, jobId: string): void {
    const operation = this.operations.get(attempt.id);
    if (!operation || operation.attempt !== attempt.attempt) return;
    if (operation.jobIds.size === 128) {
      const first = operation.jobIds.values().next().value;
      if (first) operation.jobIds.delete(first);
    }
    operation.jobIds.add(jobId);
  }

  list(inWindow: (owner: Owner, sourceWindowId: number) => boolean): TrustedLocalAIOperation[] {
    return [...this.operations.values()].flatMap((operation) => {
      if (!operation.resolution || !inWindow(operation.owner, operation.sourceWindowId)) return [];
      return [{
        id: operation.id,
        origin: operation.owner.origin,
        role: operation.role,
        model: operation.resolution.resolution.resolvedModel.repository,
        status: operation.status,
        available: this.isAvailable(operation),
        switching: operation.selecting,
        jobIds: [...operation.jobIds],
      }];
    });
  }

  chooser(id: string): TrustedLocalAIRetryChooser | undefined {
    const operation = this.operations.get(id);
    if (!operation?.resolution || operation.selecting) return undefined;
    const { resolution, owner } = operation;
    const prompt = toPrompt(operation.id, owner.origin, operation.role, resolution);
    return {
      id,
      attempt: operation.attempt,
      origin: owner.origin,
      role: prompt.role,
      running: operation.status === 'running',
      available: this.isAvailable(operation),
      candidates: prompt.candidates.filter((candidate) =>
        ['compatible', 'certified'].includes(candidate.compatibility) &&
        candidate.executable && candidate.securityAllowed &&
        modelIdentityKey(candidate.model) !== modelIdentityKey(prompt.resolvedModel),
      ),
    };
  }

  async choose(
    id: string,
    attempt: number,
    modelKey: string,
    rememberSiteChoice: boolean,
    restart: (owner: RetryOwner, previous: OperationAttempt, next: LocalAIRetryAttempt) => Promise<void>,
  ): Promise<'retrying' | 'next-run' | undefined> {
    const operation = this.operations.get(id);
    const chooser = this.chooser(id);
    const candidate = chooser?.candidates.find((item) => modelIdentityKey(item.model) === modelKey);
    if (!operation || operation.attempt !== attempt || !candidate?.model.revision) return;
    const choice = { model: candidate.model as ResolvedModelRef, rememberSiteChoice };
    if (!this.isAvailable(operation)) {
      if (this.nextChoices.size >= 128) this.nextChoices.clear();
      this.nextChoices.set(operation.requestKey, choice);
      return 'next-run';
    }
    operation.selecting = true;
    this.changed();
    const previous = { id, attempt: operation.attempt };
    try {
      operation.attempt += 1;
      operation.choice = choice;
      operation.status = 'running';
      await restart(operation.owner, previous, { id: operation.websiteId, attempt: operation.attempt });
      return 'retrying';
    } catch (error) {
      operation.status = 'failed';
      throw error;
    } finally {
      operation.selecting = false;
      this.changed();
    }
  }

  private takeNextChoice(key: string): Choice | undefined {
    const choice = this.nextChoices.get(key);
    this.nextChoices.delete(key);
    return choice;
  }

  private find(owner: Owner, id: string): Operation | undefined {
    return [...this.operations.values()].find(
      (operation) => operation.websiteId === id && sameOwner(operation.owner, owner),
    );
  }

  private isAvailable(operation: Operation): boolean {
    return operation.available && this.hasAuthority(operation.owner);
  }
}

function isAttempt(value: unknown): value is LocalAIRetryAttempt {
  if (!value || typeof value !== 'object') return false;
  const { id, attempt } = value as LocalAIRetryAttempt;
  return typeof id === 'string' && /^model_request_[a-z0-9_]{1,70}$/u.test(id) &&
    Number.isSafeInteger(attempt) && attempt >= 0;
}

function sameOwner(left: Owner, right: Owner): boolean {
  return left.tabId === right.tabId && left.webContentsId === right.webContentsId &&
    left.documentId === right.documentId;
}

function requestKey(origin: string, request: ReturnType<typeof validateModelRequest>): string {
  return JSON.stringify([origin, request]);
}
