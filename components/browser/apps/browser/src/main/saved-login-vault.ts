import { createHash, randomUUID } from 'node:crypto';
import {
  closeSync,
  constants,
  existsSync,
  fstatSync,
  linkSync,
  mkdtempSync,
  openSync,
  readSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import {
  normalizeSavedLoginOrigin,
  type SavedLogin,
  type SavedLoginList,
} from '../shared/saved-logins';

type Account = Pick<SavedLogin, 'origin' | 'username'>;
type NativeResult<T> = T | Promise<T>;

export interface SavedLoginKeychain {
  list(scope: string): NativeResult<Account[]>;
  add(scope: string, origin: string, username: string, password: string): NativeResult<void>;
  replace(scope: string, origin: string, username: string, password: string): NativeResult<void>;
  remove(scope: string, origin: string, username: string): NativeResult<void>;
  get(scope: string, origin: string, username: string, requestId: string): NativeResult<string>;
  cancelGet(requestId: string): void;
}

const unavailable = (): Error => new Error('SAVED_LOGINS_UNAVAILABLE');
const nativeErrors = {
  SAVED_PASSWORD_EXISTS: 'SAVED_LOGIN_EXISTS',
  SAVED_PASSWORD_NOT_FOUND: 'SAVED_LOGIN_NOT_FOUND',
  SAVED_PASSWORD_AUTH_CANCELLED: 'SAVED_LOGIN_AUTHENTICATION_CANCELLED',
  SAVED_PASSWORD_AUTH_FAILED: 'SAVED_LOGIN_AUTHENTICATION_FAILED',
} as const;

function validUsername(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    Boolean(value.trim()) &&
    value.length <= 512 &&
    Buffer.byteLength(value) <= 512 &&
    !/[\p{Cc}\p{Cf}\uD800-\uDFFF]/u.test(value)
  );
}

function validPassword(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 4096 &&
    Buffer.byteLength(value) <= 4096 &&
    !/[\0\r\n\uD800-\uDFFF]/u.test(value)
  );
}

export function validSavedLoginId(value: unknown): value is string {
  return typeof value === 'string' && /^[a-f0-9]{64}$/u.test(value);
}

function identity(scope: string, origin: string, username: string): string {
  return createHash('sha256')
    .update(JSON.stringify([scope, origin, username]))
    .digest('hex');
}

export class SavedLoginVault {
  private native?: SavedLoginKeychain;
  private mutation: Promise<void> = Promise.resolve();
  private mutationCount = 0;
  private generation = 0;

  constructor(
    private readonly scope: string | undefined,
    private readonly loadKeychain: () => SavedLoginKeychain,
    private readonly unprovisioned = false,
  ) {}

  get revision(): number {
    return this.generation;
  }

  async list(): Promise<SavedLoginList> {
    if (this.unprovisioned) return { available: false, logins: [], reason: 'unprovisioned' };
    try {
      return { available: true, logins: await this.accounts() };
    } catch {
      return { available: false, logins: [] };
    }
  }

  async save(value: unknown): Promise<void> {
    if (!value || typeof value !== 'object') throw new Error('INVALID_SAVED_LOGIN');
    const { site, username, password, replaceId } = value as Record<string, unknown>;
    const origin = typeof site === 'string' ? normalizeSavedLoginOrigin(site) : undefined;
    if (
      !origin ||
      !validUsername(username) ||
      !validPassword(password) ||
      (replaceId !== undefined && !validSavedLoginId(replaceId))
    )
      throw new Error('INVALID_SAVED_LOGIN');
    await this.change(async (keychain, scope) => {
      if (replaceId === undefined) {
        await keychain.add(scope, origin, username, password);
      } else {
        if (replaceId !== identity(scope, origin, username))
          throw new Error('SAVED_LOGIN_NOT_FOUND');
        await keychain.replace(scope, origin, username, password);
      }
    });
  }

  async remove(id: unknown): Promise<void> {
    if (!validSavedLoginId(id)) throw new Error('INVALID_SAVED_LOGIN');
    await this.change(async (keychain, scope) => {
      const login = (await this.accounts()).find((item) => item.id === id);
      if (!login) throw new Error('SAVED_LOGIN_NOT_FOUND');
      await keychain.remove(scope, login.origin, login.username);
    });
  }

  async authenticate(
    login: SavedLogin,
    revision: number,
    requestId: string,
    signal: AbortSignal,
  ): Promise<string> {
    if (
      signal.aborted ||
      !this.scope ||
      this.mutationCount ||
      this.revision !== revision ||
      login.id !== identity(this.scope, login.origin, login.username)
    )
      throw new Error('SAVED_LOGIN_PAGE_CHANGED');
    const password = await this.call(async (keychain, scope) => {
      const cancel = () => {
        try {
          keychain.cancelGet(requestId);
        } catch {
          // The invalidated request cannot deliver, even if the native prompt has already finished.
        }
      };
      signal.addEventListener('abort', cancel, { once: true });
      try {
        return await keychain.get(scope, login.origin, login.username, requestId);
      } finally {
        signal.removeEventListener('abort', cancel);
      }
    });
    if (signal.aborted || this.revision !== revision) throw new Error('SAVED_LOGIN_PAGE_CHANGED');
    if (!validPassword(password)) throw unavailable();
    return password;
  }

  private async accounts(): Promise<SavedLogin[]> {
    return this.call(async (keychain, scope) => {
      const accounts = await keychain.list(scope);
      return accounts.map(({ origin, username }) => {
        if (normalizeSavedLoginOrigin(origin) !== origin || !validUsername(username))
          throw unavailable();
        return { id: identity(scope, origin, username), origin, username };
      });
    });
  }

  private async call<T>(action: (keychain: SavedLoginKeychain, scope: string) => NativeResult<T>) {
    if (!this.scope) throw unavailable();
    try {
      this.native ??= this.loadKeychain();
      return await action(this.native, this.scope);
    } catch (error) {
      const code = error instanceof Error ? (error as { code?: string }).code : undefined;
      if (code && Object.hasOwn(nativeErrors, code))
        throw new Error(nativeErrors[code as keyof typeof nativeErrors]);
      if (error instanceof Error && error.message === 'SAVED_LOGIN_NOT_FOUND')
        throw new Error('SAVED_LOGIN_NOT_FOUND');
      throw unavailable();
    }
  }

  private change(action: (keychain: SavedLoginKeychain, scope: string) => NativeResult<void>) {
    this.generation++;
    this.mutationCount++;
    const task = this.mutation
      .then(() => this.call(action))
      .finally(() => {
        this.mutationCount--;
        this.generation++;
      });
    this.mutation = task.catch(() => undefined);
    return task;
  }
}

/** A new profile at a reused filesystem path must not inherit the previous vault. */
export function savedLoginProfileScope(profilePath: string, flavor: string): string {
  const profile = realpathSync(profilePath);
  const identityPath = join(profile, 'saved-login-profile');
  const readIdentity = () => {
    const fd = openSync(
      identityPath,
      constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK,
    );
    try {
      const stat = fstatSync(fd);
      if (!stat.isFile() || stat.size !== 36) throw unavailable();
      const bytes = Buffer.alloc(36);
      if (readSync(fd, bytes) !== bytes.length) throw unavailable();
      const id = bytes.toString('utf8');
      if (!/^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/u.test(id)) throw unavailable();
      return id;
    } finally {
      closeSync(fd);
    }
  };
  let id: string;
  try {
    id = readIdentity();
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    const temporary = mkdtempSync(join(profile, '.saved-login-profile-'));
    try {
      const candidate = join(temporary, 'identity');
      writeFileSync(candidate, randomUUID(), { flag: 'wx', mode: 0o600, flush: true });
      try {
        linkSync(candidate, identityPath);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      }
      id = readIdentity();
    } finally {
      rmSync(temporary, { recursive: true, force: true });
    }
  }
  return createHash('sha256')
    .update(JSON.stringify([flavor, profile, id]))
    .digest('hex');
}

export function createSavedLoginVault(options: {
  profilePath: string;
  flavor: 'release' | 'local-development' | 'source';
  resourcesPath: string;
  appPath: string;
}): SavedLoginVault {
  let scope: string | undefined;
  const supportsKeychain = process.platform === 'darwin' && process.arch === 'arm64';
  const unprovisioned =
    supportsKeychain &&
    (options.flavor !== 'release' ||
      !existsSync(join(options.resourcesPath, '..', 'embedded.provisionprofile')));
  if (supportsKeychain && !unprovisioned) {
    try {
      scope = savedLoginProfileScope(options.profilePath, options.flavor);
    } catch {
      // An unresolved profile cannot address any Keychain entries.
    }
  }
  return new SavedLoginVault(
    scope,
    () =>
      createRequire(import.meta.url)(
        options.flavor === 'source'
          ? join(options.appPath, 'build', 'helpers', 'saved_passwords.node')
          : join(options.resourcesPath, 'helpers', 'saved_passwords.node'),
      ) as SavedLoginKeychain,
    unprovisioned,
  );
}
