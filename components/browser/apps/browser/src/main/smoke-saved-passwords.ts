import { randomUUID } from 'node:crypto';
import { lstatSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { SavedLoginVault } from './saved-login-vault';

const origin = 'https://oryn-saved-passwords-smoke.test';
const phases = ['seed', 'replace', 'verify', 'cleanup', 'unavailable'] as const;
type Phase = (typeof phases)[number];

export interface SavedPasswordsSmoke {
  phase: Phase;
  profilePath: string;
  runId: string;
}

export function readSavedPasswordsSmoke(
  environment: Readonly<Record<string, string | undefined>>,
): SavedPasswordsSmoke | undefined {
  const phase = phases.find((candidate) => candidate === environment.ORYN_SAVED_PASSWORDS_SMOKE);
  if (environment.ORYN_SAVED_PASSWORDS_SMOKE === undefined) return undefined;
  const runId = environment.ORYN_SAVED_PASSWORDS_SMOKE_ID;
  if (!phase || !runId || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/u.test(runId)) {
    throw new Error('Invalid Saved passwords smoke phase or run ID.');
  }
  const profilePath = join(realpathSync(tmpdir()), `oryn-saved-passwords-smoke-${runId}`);
  const profile = lstatSync(profilePath);
  if (
    !profile.isDirectory() ||
    profile.uid !== process.getuid?.() ||
    (profile.mode & 0o777) !== 0o700
  ) {
    throw new Error('Saved passwords smoke requires a private temporary profile.');
  }
  return { phase, profilePath, runId };
}

type SmokeVault = Pick<SavedLoginVault, 'list' | 'save' | 'remove' | 'authenticate' | 'revision'>;

/** Use the production vault with fixed test origins and synthetic credentials only. */
export async function runSavedPasswordsSmoke(
  { phase, runId }: SavedPasswordsSmoke,
  vault: SmokeVault,
) {
  const username = `smoke-${runId}`;
  const first = `Synthetic-original-${runId}`;
  const replacement = `Synthetic-replacement-${runId}`;
  const input = { site: origin, username, password: first };
  const list = await vault.list();
  if (phase === 'unavailable') {
    if (list.available || list.logins.length)
      throw new Error('Expected the vault to be unavailable.');
    try {
      await vault.save(input);
    } catch (error) {
      if (error instanceof Error && error.message === 'SAVED_LOGINS_UNAVAILABLE') {
        return { phase, vaultUnavailable: true, saveRejected: true } as const;
      }
      throw error;
    }
    throw new Error('An unprovisioned vault accepted a save.');
  }
  if (!list.available) throw new Error('The native Saved passwords vault is unavailable.');
  if (list.logins.some((account) => account.origin !== origin || account.username !== username)) {
    throw new Error('Saved passwords smoke profile contains an unexpected account.');
  }
  const [account, extra] = list.logins;
  if (extra) throw new Error('Saved passwords smoke found duplicate test data.');

  if (phase === 'seed') {
    if (account) throw new Error('Saved passwords smoke profile already has a test login.');
    await vault.save(input);
    return { phase, stored: true } as const;
  }
  if (phase === 'cleanup') {
    if (account) await vault.remove(account.id);
    const afterRemoval = await vault.list();
    if (!afterRemoval.available || afterRemoval.logins.length) {
      throw new Error('The synthetic login could not be removed from Keychain.');
    }
    return { phase, clean: true } as const;
  }

  if (!account) throw new Error('The test login did not persist across launches.');
  const recovered = await vault.authenticate(
    account,
    vault.revision,
    randomUUID(),
    AbortSignal.timeout(90_000),
  );
  if (recovered !== (phase === 'replace' ? first : replacement)) {
    throw new Error('The recovered test password differs from the stored value.');
  }
  if (phase === 'replace') {
    await vault.save({ ...input, password: replacement, replaceId: account.id });
    return { phase, authenticatedOriginalAfterRestart: true, replaced: true } as const;
  }
  return { phase, authenticatedReplacementAfterRestart: true } as const;
}
