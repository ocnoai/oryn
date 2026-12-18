import { createCipheriv } from 'node:crypto';
import { runInNewContext } from 'node:vm';
import { describe, expect, it, vi } from 'vitest';
import {
  isPublisherLoginPage,
  openPublisherLoginCapture,
  PUBLISHER_ORIGIN,
  publisherLoginURL,
  verifyPublisherAuthenticatedUser,
} from '../publisher-login-capture';

const url = `${PUBLISHER_ORIGIN}/`;
const username = 'publisher-test';
const password = '  synthetic 🔒 passphrase  ';
const submittedAt = 1797498000000;

function fixture() {
  let invocation: readonly [string, string, string, number[]] | undefined;
  let finish: (value: unknown) => void = () => undefined;
  const response = new Promise((resolve) => {
    finish = resolve;
  });
  const fetcher = vi.fn(async () => ({
    ok: true,
    url: `${PUBLISHER_ORIGIN}/api/auth/status`,
    headers: new Headers({ 'Content-Type': 'application/json; charset=utf-8' }),
    json: async () => ({ authenticated: true, user: { username }, csrf: 'synthetic-server-token' }),
  }));
  const send = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    if (method === 'Page.getFrameTree')
      return {
        frameTree: {
          frame: {
            id: 'main-frame',
            loaderId: 'original-doc',
            url,
            securityOrigin: PUBLISHER_ORIGIN,
          },
        },
      };
    if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
    if (method === 'Runtime.evaluate') {
      const { expression } = params;
      if (typeof expression !== 'string') throw new Error('Expected an isolated expression');
      if (params.awaitPromise) {
        const page = {
          isSecureContext: true,
          origin: PUBLISHER_ORIGIN,
          get top() {
            return this;
          },
        };
        const verified = await runInNewContext(expression, {
          window: page,
          location: { href: url },
          navigator: {},
          fetch: fetcher,
          AbortSignal,
        });
        return { result: { value: verified } };
      }
      invocation = JSON.parse(expression.slice(expression.lastIndexOf(')(...') + 5, -1));
      return { result: { objectId: 'capture-handle' } };
    }
    if (method === 'Runtime.callFunctionOn' && params.awaitPromise) return response;
    if (method === 'Runtime.callFunctionOn') finish({ result: { value: null } });
    return {};
  });
  return {
    send,
    fetcher,
    finish,
    encryptedSubmission() {
      expect(invocation?.slice(0, 3)).toEqual([PUBLISHER_ORIGIN, url, publisherLoginURL()]);
      const key = Buffer.from(invocation?.[3] ?? []);
      const iv = Buffer.alloc(12, 1);
      const cipher = createCipheriv('aes-256-gcm', key, iv);
      cipher.setAAD(Buffer.from(JSON.stringify([username, submittedAt])));
      const ciphertext = Buffer.concat([
        cipher.update(password),
        cipher.final(),
        cipher.getAuthTag(),
      ]);
      return { username, submittedAt, iv: Array.from(iv), ciphertext: Array.from(ciphertext) };
    },
  };
}

describe('isolated Publisher login capture', () => {
  it('only arms on the exact HTTPS Publisher origin and a matching top-level document', async () => {
    expect(isPublisherLoginPage(url)).toBe(true);
    for (const other of [
      'http://publisher.oryn.ocno.ai/',
      'https://publisher.oryn.ocno.ai.invalid/',
      'https://publisher.oryn.ocno.ai:8443/',
      'https://other@publisher.oryn.ocno.ai/',
      `${url}other`,
    ]) {
      const test = fixture();
      expect(await openPublisherLoginCapture({ url: other, send: test.send })).toBeUndefined();
      expect(test.send).not.toHaveBeenCalled();
    }
    const test = fixture();
    test.send.mockResolvedValueOnce({
      frameTree: {
        frame: {
          id: 'subframe',
          loaderId: 'untrusted-doc',
          url,
          securityOrigin: 'https://other.invalid',
        },
      },
    });
    expect(await openPublisherLoginCapture({ url, send: test.send })).toBeUndefined();
    expect(test.send).toHaveBeenCalledExactlyOnceWith('Page.getFrameTree');
  });

  it('retains a one-shot encrypted candidate, even after releasing the old page', async () => {
    const test = fixture();
    const capture = await openPublisherLoginCapture({ url, send: test.send });
    expect(capture).toMatchObject({ frameId: 'main-frame', loaderId: 'original-doc' });
    const pending = capture?.next();
    test.finish({ result: { value: test.encryptedSubmission() } });
    const candidate = await pending;
    expect(candidate).toMatchObject({ username, submittedAt });
    expect(JSON.stringify(candidate)).not.toContain(password);
    await capture?.release();
    expect(await capture?.next()).toBeUndefined();
    expect(candidate?.takePassword()).toBe(password);
    expect(candidate?.takePassword()).toBeUndefined();
    expect(test.send).toHaveBeenCalledWith('Runtime.releaseObject', { objectId: 'capture-handle' });
  });

  it('discards declined or altered candidates and cancels an outstanding capture', async () => {
    for (const tampered of [true, false]) {
      const test = fixture();
      const capture = await openPublisherLoginCapture({ url, send: test.send });
      const pending = capture?.next();
      const value = test.encryptedSubmission();
      test.finish({ result: { value: tampered ? { ...value, username: 'other-user' } : value } });
      const candidate = await pending;
      expect(candidate).toBeDefined();
      if (!tampered) candidate?.discard();
      expect(candidate?.takePassword()).toBeUndefined();
      await capture?.release();
    }
    const test = fixture();
    const capture = await openPublisherLoginCapture({ url, send: test.send });
    const pending = capture?.next();
    await capture?.release();
    expect(await pending).toBeUndefined();
  });

  it('verifies the authenticated canonical username inside another isolated world', async () => {
    const test = fixture();
    expect(await verifyPublisherAuthenticatedUser({ url, send: test.send }, username)).toBe(true);
    expect(await verifyPublisherAuthenticatedUser({ url, send: test.send }, 'different-user')).toBe(
      false,
    );
    expect(test.fetcher).toHaveBeenCalledWith(`${PUBLISHER_ORIGIN}/api/auth/status`, {
      cache: 'no-store',
      credentials: 'same-origin',
      redirect: 'error',
      referrerPolicy: 'no-referrer',
      signal: expect.any(AbortSignal),
    });
    const previous = await test.fetcher.mock.results[0]?.value;
    test.fetcher.mockResolvedValueOnce({
      ...previous,
      url: 'https://other.invalid/api/auth/status',
    });
    expect(await verifyPublisherAuthenticatedUser({ url, send: test.send }, username)).toBe(false);
  });
});
