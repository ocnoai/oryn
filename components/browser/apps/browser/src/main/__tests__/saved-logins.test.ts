import { describe, expect, it, vi } from 'vitest';
import { mkdtempSync, rmSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { normalizeSavedLoginOrigin } from '../../shared/saved-logins';
import { SavedLoginFill, type SavedLoginTarget } from '../saved-login-fill';
import {
  SavedLoginVault,
  savedLoginProfileScope,
  type SavedLoginKeychain,
} from '../saved-login-vault';

const origin = 'https://accounts.fixture.test:444';
const login = { site: `${origin}/sign-in`, username: 'test-account', password: 'dummy-password' };

function fixture() {
  const entries = new Map<string, { origin: string; username: string; password: string }>();
  const key = (scope: string, origin: string, username: string) =>
    JSON.stringify([scope, origin, username]);
  const reject = (code: string): never => {
    throw Object.assign(new Error('native fixture deliberately conceals details'), { code });
  };
  const native = {
    list: vi.fn((scope: string) =>
      [...entries].flatMap(([id, { origin, username }]) =>
        JSON.parse(id)[0] === scope ? [{ origin, username }] : [],
      ),
    ),
    add: vi.fn((scope, origin, username, password) => {
      const id = key(scope, origin, username);
      if (entries.has(id)) reject('SAVED_PASSWORD_EXISTS');
      entries.set(id, { origin, username, password });
    }),
    replace: vi.fn((scope, origin, username, password) => {
      const id = key(scope, origin, username);
      if (!entries.has(id)) reject('SAVED_PASSWORD_NOT_FOUND');
      entries.set(id, { origin, username, password });
    }),
    remove: vi.fn((scope, origin, username) => {
      entries.delete(key(scope, origin, username));
    }),
    get: vi.fn((scope, origin, username) => {
      return Promise.resolve(
        entries.get(key(scope, origin, username))?.password ?? reject('SAVED_PASSWORD_NOT_FOUND'),
      );
    }),
    cancelGet: vi.fn(),
  } satisfies SavedLoginKeychain;
  const vault = new SavedLoginVault('a'.repeat(64), () => native);
  return { vault, native };
}

describe('saved login vault', () => {
  it('keeps the vault across restarts but isolates a new profile at the same path', () => {
    const profile = mkdtempSync(join(tmpdir(), 'oryn-saved-login-test-'));
    try {
      const first = savedLoginProfileScope(profile, 'release');
      expect(savedLoginProfileScope(profile, 'release')).toBe(first);
      expect(savedLoginProfileScope(profile, 'local-development')).not.toBe(first);
      unlinkSync(join(profile, 'saved-login-profile'));
      expect(savedLoginProfileScope(profile, 'release')).not.toBe(first);
    } finally {
      rmSync(profile, { recursive: true, force: true });
    }
  });

  it('uses the exact canonical HTTPS origin including the effective port', () => {
    expect(normalizeSavedLoginOrigin('https://EXAMPLE.test:443/login')).toBe(
      'https://example.test',
    );
    expect(normalizeSavedLoginOrigin('https://example.test:444/login')).toBe(
      'https://example.test:444',
    );
    for (const value of [
      'http://example.test',
      'https://example.test\\other',
      'https://a:b@example.test',
      'file:///local',
    ])
      expect(normalizeSavedLoginOrigin(value)).toBeUndefined();
  });

  it('exposes metadata, keeps profiles separate, and requires the exact account for replacement', async () => {
    const { vault, native } = fixture();
    const otherProfile = new SavedLoginVault('b'.repeat(64), () => native);
    expect(await vault.list()).toEqual({ available: true, logins: [] });
    await vault.save(login);
    const reopened = new SavedLoginVault('a'.repeat(64), () => native);
    const { logins } = await reopened.list();
    expect(logins).toEqual([{ id: expect.any(String), origin, username: login.username }]);
    expect((await otherProfile.list()).logins).toEqual([]);
    await expect(vault.save(login)).rejects.toThrow('SAVED_LOGIN_EXISTS');
    const replaceId = logins[0]!.id;
    await expect(vault.save({ ...login, username: 'other', replaceId })).rejects.toThrow(
      'SAVED_LOGIN_NOT_FOUND',
    );
    await vault.save({ ...login, password: 'updated-dummy', replaceId });
    expect(native.replace).toHaveBeenCalledWith(
      'a'.repeat(64),
      origin,
      login.username,
      'updated-dummy',
    );
    await vault.remove(replaceId);
    expect((await reopened.list()).logins).toEqual([]);
    expect(native.get).not.toHaveBeenCalled();
  });

  it('fails closed without a protected store and hides unrecognized native errors', async () => {
    const { vault, native } = fixture();
    native.list.mockImplementationOnce(() => {
      throw new Error('contents of a native exception');
    });
    expect(await vault.list()).toEqual({ available: false, logins: [] });
    const disabled = new SavedLoginVault(undefined, () => native);
    await expect(disabled.save(login)).rejects.toThrow('SAVED_LOGINS_UNAVAILABLE');
    await expect(vault.save({ ...login, password: '\n' })).rejects.toThrow('INVALID_SAVED_LOGIN');
    expect(native.add).not.toHaveBeenCalled();
  });

  it('reports a missing provisioning profile without opening the Keychain', async () => {
    const loadKeychain = vi.fn(() => fixture().native);
    const vault = new SavedLoginVault(undefined, loadKeychain, true);
    expect(await vault.list()).toEqual({ available: false, logins: [], reason: 'unprovisioned' });
    await expect(vault.save(login)).rejects.toThrow('SAVED_LOGINS_UNAVAILABLE');
    expect(loadKeychain).not.toHaveBeenCalled();
  });
});

async function fillFixture() {
  const { vault, native } = fixture();
  await vault.save(login);
  let validForm = true;
  let sentLogin: unknown[] | undefined;
  let target: SavedLoginTarget | undefined = {
    key: 'initial-document',
    url: login.site,
    origin,
    send: vi.fn(async (method: string, params = {}) => {
      if (method === 'Page.getFrameTree')
        return {
          frameTree: { frame: { id: 'main-frame', url: login.site, securityOrigin: origin } },
        };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 1 };
      if (method === 'Runtime.evaluate')
        return { result: validForm ? { objectId: 'original-form' } : {} };
      if (method === 'Runtime.callFunctionOn') {
        const args = Reflect.get(params, 'arguments') as unknown[];
        if (args.length > 0) sentLogin = args;
        return { result: { value: validForm } };
      }
      return {};
    }),
  };
  const fill = new SavedLoginFill(vault);
  const window = {};
  const currentTarget = () => target;
  const offer = (owner = window) => fill.offer(owner, currentTarget);
  let cancel: (() => void) | undefined;
  const run = (requestId: string, id: string, owner = window) =>
    fill.fill(owner, currentTarget, requestId, id, (_changed, invalidate) => {
      cancel = invalidate;
      return () => {
        cancel = undefined;
      };
    });
  return {
    native,
    vault,
    offer,
    run,
    get delivery() {
      return sentLogin;
    },
    switchTab() {
      target = undefined;
      cancel?.();
    },
    changeForm() {
      validForm = false;
    },
  };
}

describe('saved login fill', () => {
  it('binds a one-time fill to its window and requests fresh auth for each fill', async () => {
    const context = await fillFixture();
    const options = (await context.offer())!;
    expect(options.origin).toBe(origin);
    const id = options.logins[0]!.id;
    await expect(context.run(options.requestId, id, {})).rejects.toThrow(
      'SAVED_LOGIN_PAGE_CHANGED',
    );
    await expect(context.run(options.requestId, id)).resolves.toBeUndefined();
    expect(context.delivery).toEqual([{ value: login.username }, { value: login.password }]);
    await expect(context.run(options.requestId, id)).rejects.toThrow('SAVED_LOGIN_PAGE_CHANGED');
    const next = (await context.offer())!;
    await context.run(next.requestId, id);
    expect(context.native.get).toHaveBeenCalledTimes(2);
    expect(next.requestId).not.toBe(options.requestId);
  });

  it('cancels retrieval on a tab switch and delivers nothing', async () => {
    const context = await fillFixture();
    const options = (await context.offer())!;
    const requestId = options.requestId;
    let finish!: (value: string) => void;
    context.native.get.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    const filling = context.run(requestId, options.logins[0]!.id);
    const expected = expect(filling).rejects.toThrow('SAVED_LOGIN_PAGE_CHANGED');
    await vi.waitFor(() => expect(context.native.get).toHaveBeenCalledTimes(1));
    context.switchTab();
    expect(context.native.cancelGet).toHaveBeenCalledWith(requestId);
    finish(login.password);
    await expected;
    expect(context.delivery).toBeUndefined();
  });

  it('checks the live form again after authentication and preserves cancellation', async () => {
    const context = await fillFixture();
    const options = (await context.offer())!;
    const id = options.logins[0]!.id;
    context.native.get.mockRejectedValueOnce(
      Object.assign(new Error(), { code: 'SAVED_PASSWORD_AUTH_CANCELLED' }),
    );
    await expect(context.run(options.requestId, id)).rejects.toThrow(
      'SAVED_LOGIN_AUTHENTICATION_CANCELLED',
    );
    const next = (await context.offer())!;
    context.native.get.mockImplementationOnce(async () => {
      context.changeForm();
      return login.password;
    });
    await expect(context.run(next.requestId, id)).rejects.toThrow('SAVED_LOGIN_PAGE_CHANGED');
    expect(context.delivery).toBeUndefined();
  });
});
