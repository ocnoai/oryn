import { randomUUID } from 'node:crypto';

import type { SavedLoginSaveOffer } from '../shared/saved-logins';
import {
  PUBLISHER_ORIGIN,
  isPublisherLoginPage,
  openPublisherLoginCapture,
  publisherLoginURL,
  verifyPublisherAuthenticatedUser,
  type PublisherLoginCandidate,
  type PublisherLoginCapture,
} from './publisher-login-capture';
import type { SavedLoginTarget } from './saved-login-fill';
import type { SavedLoginVault } from './saved-login-vault';

export interface PublisherSaveTarget extends SavedLoginTarget {
  tabId: string;
  contentsId: number;
}

interface LoginRequest {
  id: string;
  startedAt: number;
  succeeded: boolean;
}

interface ObservedDocument {
  target: PublisherSaveTarget;
  capture?: PublisherLoginCapture;
  request?: LoginRequest;
  candidate?: PublisherLoginCandidate;
  reloading: boolean;
  verifying: boolean;
  expires?: NodeJS.Timeout;
}

interface PendingOffer {
  target: PublisherSaveTarget;
  summary: SavedLoginSaveOffer;
  candidate: PublisherLoginCandidate;
  expires: NodeJS.Timeout;
}

const SUBMIT_MATCH_MS = 2_000;
const LOGIN_DEADLINE_MS = 15_000;
const OFFER_DEADLINE_MS = 60_000;
const pageChanged = () => new Error('SAVED_LOGIN_PAGE_CHANGED');

/** One offer per active tab, bound to Publisher's confirmed sign-in and the new document. */
export class PublisherSavePrompt {
  private observed?: ObservedDocument;
  private offer?: PendingOffer;
  private completedDocument?: string;
  private readonly origin: string;

  constructor(
    private readonly options: {
      getTarget: () => PublisherSaveTarget | undefined;
      getVault: () => SavedLoginVault;
      publish: (offer: SavedLoginSaveOffer | null) => void;
      origin?: string;
    },
  ) {
    this.origin = options.origin ?? PUBLISHER_ORIGIN;
  }

  update(): void {
    const target = this.options.getTarget();
    if (this.offer && this.offer.target.key !== target?.key) this.clearOffer();
    const observed = this.observed;
    if (observed?.reloading) {
      if (target) void this.confirm(observed, target);
      return;
    }
    if (observed && target && observed.target.key !== target.key) this.stopObserving();
    if (
      this.observed ||
      this.offer ||
      !target ||
      target.key === this.completedDocument ||
      target.origin !== this.origin ||
      !isPublisherLoginPage(target.url, this.origin)
    )
      return;
    const attempt: ObservedDocument = { target, reloading: false, verifying: false };
    this.observed = attempt;
    void this.open(attempt);
  }

  navigationStarted(contentsId: number, url: string, sameDocument = false): void {
    if (
      sameDocument &&
      (this.offer?.target.url === url ||
        (this.observed?.reloading && url === new URL('/', this.origin).href) ||
        this.observed?.target.url === url)
    )
      return;
    if (this.offer?.target.contentsId === contentsId) this.clearOffer();
    const observed = this.observed;
    if (observed?.target.contentsId !== contentsId) return;
    if (
      !observed.reloading &&
      observed.request?.succeeded &&
      url === new URL('/', this.origin).href
    ) {
      observed.reloading = true;
      return;
    }
    this.stopObserving();
  }

  contentsUnavailable(contentsId: number): void {
    if (this.offer?.target.contentsId === contentsId) this.clearOffer();
    if (this.observed?.target.contentsId === contentsId) this.stopObserving();
  }

  observeNetwork(contentsId: number, method: string, params: Record<string, unknown>): void {
    const observed = this.observed;
    const capture = observed?.capture;
    if (
      !observed ||
      !capture ||
      observed.target.contentsId !== contentsId ||
      observed.reloading ||
      !method.startsWith('Network.')
    )
      return;
    if (method === 'Network.requestWillBeSent') {
      const request = params.request as { url?: string; method?: string } | undefined;
      if (
        params.frameId !== capture.frameId ||
        params.loaderId !== capture.loaderId ||
        params.type !== 'Fetch' ||
        request?.method !== 'POST' ||
        request.url !== publisherLoginURL(this.origin) ||
        typeof params.requestId !== 'string' ||
        typeof params.wallTime !== 'number' ||
        !Number.isFinite(params.wallTime)
      )
        return;
      if (this.options.getTarget()?.key !== observed.target.key) {
        this.stopObserving();
        return;
      }
      if (observed.request || params.redirectResponse) {
        this.stopObserving();
        return;
      }
      observed.request = {
        id: params.requestId,
        startedAt: params.wallTime * 1_000,
        succeeded: false,
      };
      this.startDeadline(observed);
      if (observed.candidate && !this.matches(observed.request, observed.candidate))
        this.stopObserving();
      return;
    }
    const request = observed.request;
    if (!request || params.requestId !== request.id) return;
    if (method === 'Network.loadingFailed') {
      this.restartObservation();
      return;
    }
    if (method !== 'Network.responseReceived') return;
    if (this.options.getTarget()?.key !== observed.target.key) {
      this.stopObserving();
      return;
    }
    const response = params.response as
      | {
          url?: string;
          status?: number;
          fromDiskCache?: boolean;
          fromServiceWorker?: boolean;
          fromPrefetchCache?: boolean;
        }
      | undefined;
    if (
      params.frameId !== capture.frameId ||
      params.loaderId !== capture.loaderId ||
      params.type !== 'Fetch' ||
      response?.url !== publisherLoginURL(this.origin) ||
      response.status !== 200 ||
      response.fromDiskCache ||
      response.fromServiceWorker ||
      response.fromPrefetchCache
    ) {
      this.restartObservation();
      return;
    }
    request.succeeded = true;
  }

  cancel(): void {
    this.stopObserving();
    this.clearOffer();
  }

  async respond(id: unknown, decision: unknown): Promise<boolean> {
    const offer = this.offer;
    if (!offer || id !== offer.summary.id || (decision !== 'save' && decision !== 'dismiss'))
      throw pageChanged();
    this.offer = undefined;
    clearTimeout(offer.expires);
    try {
      if (decision === 'dismiss') return false;
      if (this.options.getTarget()?.key !== offer.target.key) throw pageChanged();
      let password = offer.candidate.takePassword();
      if (!password) throw pageChanged();
      try {
        await this.options.getVault().save({
          site: offer.summary.origin,
          username: offer.summary.username,
          password,
        });
      } finally {
        password = undefined;
      }
      return true;
    } finally {
      offer.candidate.discard();
      if (!this.offer) this.options.publish(null);
    }
  }

  private async open(observed: ObservedDocument): Promise<void> {
    try {
      const { target } = observed;
      const { available } = await this.options.getVault().list();
      if (this.observed !== observed) return;
      if (!available || this.options.getTarget()?.key !== target.key) {
        this.stopObserving();
        return;
      }
      const capture = await openPublisherLoginCapture(target, this.origin);
      if (this.observed !== observed) {
        await capture?.release();
        return;
      }
      if (!capture) {
        this.completedDocument = target.key;
        this.stopObserving();
        return;
      }
      observed.capture = capture;
      void this.waitForCandidate(observed);
    } catch {
      if (this.observed === observed) this.stopObserving();
    }
  }

  private async waitForCandidate(observed: ObservedDocument): Promise<void> {
    try {
      const candidate = await observed.capture?.next();
      if (this.observed !== observed) {
        candidate?.discard();
        return;
      }
      if (!candidate) {
        this.stopObserving();
        return;
      }
      if (observed.request && !this.matches(observed.request, candidate)) {
        candidate.discard();
        if (observed.reloading) this.stopObserving();
        else this.restartObservation();
        return;
      }
      observed.candidate = candidate;
      this.startDeadline(observed);
      this.update();
    } catch {
      if (this.observed === observed) this.stopObserving();
    }
  }

  private startDeadline(observed: ObservedDocument): void {
    if (observed.expires) return;
    observed.expires = setTimeout(() => {
      if (this.observed === observed) this.restartObservation();
    }, LOGIN_DEADLINE_MS);
    observed.expires.unref();
  }

  private matches(request: LoginRequest, candidate: PublisherLoginCandidate): boolean {
    const elapsed = request.startedAt - candidate.submittedAt;
    return elapsed >= -50 && elapsed <= SUBMIT_MATCH_MS;
  }

  private restartObservation(): void {
    this.stopObserving();
    this.update();
  }

  private async confirm(observed: ObservedDocument, target: PublisherSaveTarget): Promise<void> {
    const { candidate, request } = observed;
    if (
      observed.verifying ||
      !candidate ||
      !request?.succeeded ||
      !this.matches(request, candidate) ||
      observed.target.key === target.key ||
      observed.target.contentsId !== target.contentsId ||
      target.url !== new URL('/', this.origin).href
    )
      return;
    observed.verifying = true;
    this.completedDocument = target.key;
    try {
      const authenticated = await verifyPublisherAuthenticatedUser(
        target,
        candidate.username,
        this.origin,
      );
      const current = () =>
        this.observed === observed && this.options.getTarget()?.key === target.key;
      if (!authenticated || !current()) return;
      const { available, logins } = await this.options.getVault().list();
      if (
        !available ||
        !current() ||
        logins.some(
          (login) => login.origin === target.origin && login.username === candidate.username,
        )
      )
        return;
      const summary = {
        id: randomUUID(),
        tabId: target.tabId,
        origin: target.origin,
        username: candidate.username,
      };
      const expires = setTimeout(() => this.clearOffer(), OFFER_DEADLINE_MS);
      expires.unref();
      observed.candidate = undefined;
      this.offer = { target, summary, candidate, expires };
      this.options.publish(summary);
    } catch {
      // The page and the vault both fail closed if they lose authority.
    } finally {
      if (this.observed === observed) this.stopObserving();
    }
  }

  private stopObserving(): void {
    const observed = this.observed;
    this.observed = undefined;
    if (!observed) return;
    if (observed.expires) clearTimeout(observed.expires);
    observed.candidate?.discard();
    void observed.capture?.release().catch(() => undefined);
  }

  private clearOffer(): void {
    const offer = this.offer;
    if (!offer) return;
    this.offer = undefined;
    clearTimeout(offer.expires);
    offer.candidate.discard();
    this.options.publish(null);
  }
}
