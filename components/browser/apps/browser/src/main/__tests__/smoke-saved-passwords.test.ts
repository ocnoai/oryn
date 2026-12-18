import { randomUUID } from 'node:crypto';
import { chmodSync, mkdirSync, realpathSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { SavedLogin } from '../../shared/saved-logins';
import {
  readSavedPasswordsSmoke,
  runSavedPasswordsSmoke,
  type SavedPasswordsSmoke,
} from '../smoke-saved-passwords';

const runId = randomUUID();
const origin = 'https://oryn-saved-passwords-smoke.test';
const account: SavedLogin = { id: 'a'.repeat(64), origin, username: `smoke-${runId}` };

function fixture(initialPassword?: string) {
  let credential = initialPassword;
  return {
    list: vi.fn(async () => ({ available: true, logins: credential ? [account] : [] })),
    save: vi.fn(async (value: { password: string }) => {
      credential = value.password;
    }),
    remove: vi.fn(async () => {
      credential = undefined;
    }),
    authenticate: vi.fn(async () => credential ?? ''),
    revision: 1,
  };
}

function smoke(phase: SavedPasswordsSmoke['phase']): SavedPasswordsSmoke {
  return { phase, profilePath: '/isolated-smoke-test', runId };
}

describe('Saved passwords packaged smoke', () => {
  it('requires an explicitly opted-in, owner-only temporary profile and rejects symlinks', () => {
    const root = realpathSync(tmpdir());
    const profilePath = join(root, `oryn-saved-passwords-smoke-${runId}`);
    const otherPath = join(root, `oryn-saved-passwords-smoke-other-${runId}`);
    const config = {
      ORYN_SAVED_PASSWORDS_SMOKE: 'seed',
      ORYN_SAVED_PASSWORDS_SMOKE_ID: runId,
      ORYN_PROFILE_ROOT: '/regular-browser-profile',
    };
    expect(readSavedPasswordsSmoke({})).toBeUndefined();
    expect(() =>
      readSavedPasswordsSmoke({ ...config, ORYN_SAVED_PASSWORDS_SMOKE_ID: '../outside' }),
    ).toThrow();
    try {
      mkdirSync(profilePath, { mode: 0o700 });
      expect(readSavedPasswordsSmoke(config)).toEqual({ phase: 'seed', profilePath, runId });
      chmodSync(profilePath, 0o755);
      expect(() => readSavedPasswordsSmoke(config)).toThrow('private temporary profile');
      rmSync(profilePath, { recursive: true });
      mkdirSync(otherPath, { mode: 0o700 });
      symlinkSync(otherPath, profilePath);
      expect(() => readSavedPasswordsSmoke(config)).toThrow('private temporary profile');
    } finally {
      rmSync(profilePath, { recursive: true, force: true });
      rmSync(otherPath, { recursive: true, force: true });
    }
  });

  it('requires both authenticated values to match and removes only its synthetic account', async () => {
    const vault = fixture();
    await expect(runSavedPasswordsSmoke(smoke('seed'), vault)).resolves.toEqual({
      phase: 'seed',
      stored: true,
    });
    await expect(runSavedPasswordsSmoke(smoke('replace'), vault)).resolves.toMatchObject({
      authenticatedOriginalAfterRestart: true,
      replaced: true,
    });
    await expect(runSavedPasswordsSmoke(smoke('verify'), vault)).resolves.toMatchObject({
      authenticatedReplacementAfterRestart: true,
    });
    expect(vault.authenticate).toHaveBeenCalledTimes(2);
    expect(vault.authenticate.mock.lastCall).not.toEqual(vault.authenticate.mock.calls[0]);
    await expect(runSavedPasswordsSmoke(smoke('cleanup'), vault)).resolves.toEqual({
      phase: 'cleanup',
      clean: true,
    });
    expect(vault.remove).toHaveBeenCalledWith(account.id);
  });

  it('fails when an authenticated read returns a different password and refuses cleanup of foreign data', async () => {
    const vault = fixture('wrong password');
    await expect(runSavedPasswordsSmoke(smoke('replace'), vault)).rejects.toThrow(
      'differs from the stored value',
    );
    expect(vault.save).not.toHaveBeenCalled();
    vault.list.mockResolvedValueOnce({
      available: true,
      logins: [{ ...account, username: 'other' }],
    });
    await expect(runSavedPasswordsSmoke(smoke('cleanup'), vault)).rejects.toThrow(
      'unexpected account',
    );
    expect(vault.remove).not.toHaveBeenCalled();
  });

  it('requires an explicit native save refusal for the unprovisioned test', async () => {
    const vault = fixture();
    vault.list.mockResolvedValue({ available: false, logins: [] });
    await expect(runSavedPasswordsSmoke(smoke('unavailable'), vault)).rejects.toThrow(
      'accepted a save',
    );
    vault.save.mockRejectedValue(new Error('SAVED_LOGINS_UNAVAILABLE'));
    await expect(runSavedPasswordsSmoke(smoke('unavailable'), vault)).resolves.toEqual({
      phase: 'unavailable',
      vaultUnavailable: true,
      saveRejected: true,
    });
    await expect(runSavedPasswordsSmoke(smoke('seed'), vault)).rejects.toThrow(
      'native Saved passwords vault is unavailable',
    );
  });
});
