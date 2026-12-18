import { createDecipheriv, randomBytes } from 'node:crypto';
import { normalizeSavedLoginOrigin } from '../shared/saved-logins';
import type { SavedLoginDocumentCommand } from './saved-login-form';

export const PUBLISHER_ORIGIN = 'https://publisher.oryn.ocno.ai';

interface PublisherLoginDocument {
  url: string;
  send: SavedLoginDocumentCommand;
}

export interface PublisherLoginCandidate {
  username: string;
  submittedAt: number;
  takePassword(): string | undefined;
  discard(): void;
}

export interface PublisherLoginCapture {
  frameId: string;
  loaderId: string;
  next(): Promise<PublisherLoginCandidate | undefined>;
  release(): Promise<void>;
}

export function publisherLoginURL(origin = PUBLISHER_ORIGIN): string {
  return `${origin}/api/auth/login`;
}

export function isPublisherLoginPage(url: string, origin = PUBLISHER_ORIGIN): boolean {
  return normalizeSavedLoginOrigin(url) === origin && new URL(url).pathname === '/';
}

/** This function executes in a private Chromium world. */
function armPublisherForm(
  origin: string,
  committedURL: string,
  destination: string,
  rawKey: number[],
) {
  const documentMatches = () =>
    window.top === window &&
    window.isSecureContext &&
    window.origin === origin &&
    location.href === committedURL &&
    document.visibilityState === 'visible' &&
    !navigator.serviceWorker?.controller;

  if (!documentMatches()) return null;

  const keyBytes = new Uint8Array(rawKey);
  const encryptionKey = crypto.subtle.importKey('raw', keyBytes, 'AES-GCM', false, ['encrypt']);
  keyBytes.fill(0);
  rawKey.fill(0);

  const listeners = new AbortController();
  let intent: { form: HTMLFormElement; submitter: HTMLButtonElement } | undefined;
  let settle: (value: object | null) => void = () => undefined;
  const pending = new Promise<object | null>((resolve) => {
    settle = resolve;
  });

  function visible(element: HTMLElement): boolean {
    return (
      !element.matches(':disabled, [readonly], [inert] *, [hidden] *') &&
      element.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
      element.getClientRects().length > 0
    );
  }

  function loginForm() {
    if (!documentMatches()) return undefined;
    const form = document.getElementById('auth-form');
    const username = document.getElementById('auth-username');
    const password = document.getElementById('auth-password');
    if (
      !(form instanceof HTMLFormElement) ||
      !(username instanceof HTMLInputElement) ||
      !(password instanceof HTMLInputElement) ||
      username.form !== form ||
      password.form !== form ||
      !form.contains(username) ||
      !form.contains(password) ||
      username.type !== 'text' ||
      username.name !== 'username' ||
      username.autocomplete !== 'username' ||
      password.type !== 'password' ||
      password.name !== 'password' ||
      password.autocomplete !== 'current-password' ||
      form.method !== 'post' ||
      form.action !== destination ||
      (form.target && form.target.toLowerCase() !== '_self') ||
      document.querySelector('base[target]') ||
      !visible(username) ||
      !visible(password)
    )
      return undefined;
    const controls = Array.from(form.elements);
    const submitter = form.querySelector('button[type="submit"]');
    if (
      controls.length !== 3 ||
      !(submitter instanceof HTMLButtonElement) ||
      submitter.form !== form ||
      !visible(submitter) ||
      submitter.matches('[formaction], [formmethod], [formtarget], [formenctype], [formnovalidate]')
    )
      return undefined;
    return { form, username, password, submitter };
  }

  function rememberIntent(event: MouseEvent | KeyboardEvent) {
    if (
      !event.isTrusted ||
      !navigator.userActivation.isActive ||
      !(event.target instanceof Element)
    )
      return;
    const form = loginForm();
    if (!form) return;
    const target = event.target;
    const triggersSubmit =
      form.submitter.contains(target) ||
      (event instanceof KeyboardEvent &&
        event.key === 'Enter' &&
        (target === form.username || target === form.password));
    if (!triggersSubmit) return;
    if (event instanceof KeyboardEvent && (event.key !== 'Enter' || event.isComposing)) return;
    const current = { form: form.form, submitter: form.submitter };
    intent = current;
    setTimeout(() => {
      if (intent === current) intent = undefined;
    }, 0);
  }

  async function encrypt(username: string, submittedAt: number, password: Uint8Array<ArrayBuffer>) {
    try {
      const iv = crypto.getRandomValues(new Uint8Array(12));
      const additionalData = new TextEncoder().encode(JSON.stringify([username, submittedAt]));
      const ciphertext = await crypto.subtle.encrypt(
        { name: 'AES-GCM', iv, additionalData },
        await encryptionKey,
        password,
      );
      settle({
        username,
        submittedAt,
        iv: Array.from(iv),
        ciphertext: Array.from(new Uint8Array(ciphertext)),
      });
    } catch {
      settle(null);
    } finally {
      password.fill(0);
    }
  }

  function onSubmit(event: SubmitEvent) {
    const activation = intent;
    if (!activation || !event.isTrusted || event.defaultPrevented) return;
    intent = undefined;
    const form = loginForm();
    if (
      !form ||
      event.target !== form.form ||
      activation.form !== form.form ||
      event.submitter !== form.submitter ||
      activation.submitter !== form.submitter
    )
      return;
    const username = form.username.value.trim().toLowerCase();
    const password = form.password.value;
    if (!/^[a-z0-9_.-]{3,40}$/u.test(username) || !password || [...password].length > 128) return;
    listeners.abort();
    void encrypt(username, Date.now(), new TextEncoder().encode(password));
  }

  window.addEventListener('click', rememberIntent, { capture: true, signal: listeners.signal });
  window.addEventListener('keydown', rememberIntent, { capture: true, signal: listeners.signal });
  window.addEventListener('submit', onSubmit, { capture: true, signal: listeners.signal });
  return {
    next: () => pending,
    cancel() {
      intent = undefined;
      listeners.abort();
      settle(null);
    },
  };
}

/** This function executes in a private Chromium world and discloses only an account match. */
async function publisherSessionMatches(origin: string, committedURL: string, username: string) {
  if (
    window.top !== window ||
    !window.isSecureContext ||
    window.origin !== origin ||
    location.href !== committedURL ||
    navigator.serviceWorker?.controller
  )
    return false;
  const endpoint = `${origin}/api/auth/status`;
  const response = await fetch(endpoint, {
    cache: 'no-store',
    credentials: 'same-origin',
    redirect: 'error',
    referrerPolicy: 'no-referrer',
    signal: AbortSignal.timeout(3000),
  });
  if (
    !response.ok ||
    response.url !== endpoint ||
    !response.headers.get('content-type')?.startsWith('application/json')
  )
    return false;
  const status = (await response.json()) as {
    authenticated?: unknown;
    user?: { username?: unknown };
  };
  return status?.authenticated === true && status.user?.username === username;
}

function runtimeResult(response: unknown): { objectId?: string; value?: unknown } | undefined {
  const value = response as {
    exceptionDetails?: unknown;
    result?: { objectId?: string; value?: unknown };
  } | null;
  return value?.exceptionDetails ? undefined : value?.result;
}

async function publisherWorld(target: PublisherLoginDocument, origin: string, worldName: string) {
  if (!isPublisherLoginPage(target.url, origin)) return undefined;
  const tree = (await target.send('Page.getFrameTree')) as {
    frameTree?: {
      frame?: { id?: string; loaderId?: string; url?: string; securityOrigin?: string };
    };
  };
  const frame = tree?.frameTree?.frame;
  if (
    !frame?.id ||
    !frame.loaderId ||
    frame.url !== target.url.split('#')[0] ||
    frame.securityOrigin !== origin
  )
    return undefined;
  const world = (await target.send('Page.createIsolatedWorld', {
    frameId: frame.id,
    worldName,
  })) as {
    executionContextId?: number;
  };
  if (!Number.isInteger(world?.executionContextId)) return undefined;
  return { frameId: frame.id, loaderId: frame.loaderId, contextId: world.executionContextId };
}

function bytes(value: unknown, minLength: number, maxLength: number): Buffer | undefined {
  if (
    !Array.isArray(value) ||
    value.length < minLength ||
    value.length > maxLength ||
    !value.every(
      (byte: unknown) => Number.isInteger(byte) && Number(byte) >= 0 && Number(byte) <= 255,
    )
  )
    return undefined;
  return Buffer.from(value);
}

function encryptedCandidate(payload: unknown, key: Buffer): PublisherLoginCandidate | undefined {
  const value = payload as {
    username?: unknown;
    submittedAt?: unknown;
    iv?: unknown;
    ciphertext?: unknown;
  } | null;
  if (
    typeof value?.username !== 'string' ||
    !/^[a-z0-9_.-]{3,40}$/u.test(value.username) ||
    typeof value.submittedAt !== 'number' ||
    !Number.isSafeInteger(value.submittedAt) ||
    value.submittedAt < 1
  )
    return undefined;
  const { username, submittedAt } = value;
  const iv = bytes(value.iv, 12, 12);
  const ciphertext = bytes(value.ciphertext, 17, 512 + 16);
  if (!iv || !ciphertext) return undefined;
  let available = true;
  const discard = () => {
    available = false;
    key.fill(0);
    ciphertext.fill(0);
  };
  return {
    username,
    submittedAt,
    discard,
    takePassword() {
      if (!available) return undefined;
      let plaintext: Buffer | undefined;
      try {
        const decipher = createDecipheriv('aes-256-gcm', key, iv);
        decipher.setAAD(Buffer.from(JSON.stringify([username, submittedAt])));
        decipher.setAuthTag(ciphertext.subarray(-16));
        plaintext = decipher.update(ciphertext.subarray(0, -16));
        decipher.final();
        return plaintext.toString('utf8');
      } catch {
        return undefined;
      } finally {
        plaintext?.fill(0);
        discard();
      }
    },
  };
}

export async function openPublisherLoginCapture(
  target: PublisherLoginDocument,
  origin = PUBLISHER_ORIGIN,
): Promise<PublisherLoginCapture | undefined> {
  let key: Buffer | undefined;
  try {
    const world = await publisherWorld(target, origin, 'oryn:publisher-login-capture');
    if (!world) return undefined;
    key = randomBytes(32);
    const invocation = [origin, target.url, publisherLoginURL(origin), Array.from(key)];
    const handle = runtimeResult(
      await target.send('Runtime.evaluate', {
        contextId: world.contextId,
        expression: `(${armPublisherForm.toString()})(...${JSON.stringify(invocation)})`,
        timeout: 1000,
        silent: true,
      }),
    )?.objectId;
    if (!handle) {
      key.fill(0);
      return undefined;
    }
    let waiting = false;
    let released = false;
    return {
      frameId: world.frameId,
      loaderId: world.loaderId,
      async next() {
        if (waiting || released || !key) return undefined;
        waiting = true;
        try {
          const result = runtimeResult(
            await target.send('Runtime.callFunctionOn', {
              objectId: handle,
              functionDeclaration: 'function () { return this.next(); }',
              awaitPromise: true,
              returnByValue: true,
              silent: true,
            }),
          );
          if (!key || released) return undefined;
          const candidate = encryptedCandidate(result?.value, key);
          if (candidate) key = undefined;
          return candidate;
        } catch {
          return undefined;
        } finally {
          key?.fill(0);
          key = undefined;
        }
      },
      async release() {
        if (released) return;
        released = true;
        key?.fill(0);
        key = undefined;
        await target
          .send('Runtime.callFunctionOn', {
            objectId: handle,
            functionDeclaration: 'function () { this.cancel(); }',
            silent: true,
          })
          .catch(() => undefined);
        await target.send('Runtime.releaseObject', { objectId: handle }).catch(() => undefined);
      },
    };
  } catch {
    key?.fill(0);
    return undefined;
  }
}

export async function verifyPublisherAuthenticatedUser(
  target: PublisherLoginDocument,
  username: string,
  origin = PUBLISHER_ORIGIN,
): Promise<boolean> {
  try {
    const world = await publisherWorld(target, origin, 'oryn:publisher-login-verify');
    if (!world) return false;
    const invocation = [origin, target.url, username];
    return (
      runtimeResult(
        await target.send('Runtime.evaluate', {
          contextId: world.contextId,
          expression: `(${publisherSessionMatches.toString()})(...${JSON.stringify(invocation)})`,
          awaitPromise: true,
          returnByValue: true,
          timeout: 1000,
          silent: true,
        }),
      )?.value === true
    );
  } catch {
    return false;
  }
}
