import { randomUUID } from 'node:crypto';
import type { SavedLoginFillOptions } from '../shared/saved-logins';
import { openSavedLoginForm, type SavedLoginDocumentCommand } from './saved-login-form';
import { validSavedLoginId, type SavedLoginVault } from './saved-login-vault';

export interface SavedLoginTarget {
  key: string;
  origin: string;
  url: string;
  send: SavedLoginDocumentCommand;
}

type Target = () => SavedLoginTarget | undefined;
type Ticket = SavedLoginFillOptions & { key: string; revision: number; expires: number };

const OFFER_LIFETIME = 120_000;
const pageChanged = () => new Error('SAVED_LOGIN_PAGE_CHANGED');

export class SavedLoginFill {
  private readonly offers = new WeakMap<object, Ticket>();
  private busy = false;

  constructor(private readonly vault: SavedLoginVault) {}

  async offer(owner: object, getTarget: Target): Promise<SavedLoginFillOptions | null> {
    const target = getTarget();
    if (!target || this.busy) return null;
    const revision = this.vault.revision;
    const current = () =>
      !this.busy && this.vault.revision === revision && getTarget()?.key === target.key;
    const { available, logins } = await this.vault.list();
    const matches = logins.filter((login) => login.origin === target.origin);
    if (!available || !matches.length || !current()) return null;
    const form = await openSavedLoginForm(target.send, target.origin, target.url, current).catch(
      () => undefined,
    );
    if (!form) return null;
    try {
      if (!current()) return null;
      const previous = this.offers.get(owner);
      const requestId =
        previous?.key === target.key &&
        previous.revision === revision &&
        previous.expires > Date.now()
          ? previous.requestId
          : randomUUID();
      const options = { requestId, origin: target.origin, logins: matches };
      this.offers.set(owner, {
        ...options,
        key: target.key,
        revision,
        expires: Date.now() + OFFER_LIFETIME,
      });
      return options;
    } finally {
      await form.release();
    }
  }

  async fill(
    owner: object,
    getTarget: Target,
    requestId: unknown,
    id: unknown,
    watch: (onChange: () => void, cancel: () => void) => () => void,
  ): Promise<void> {
    if (!validSavedLoginId(id) || typeof requestId !== 'string') throw pageChanged();
    if (this.busy) throw new Error('SAVED_LOGIN_BUSY');
    const ticket = this.offers.get(owner);
    if (ticket?.requestId !== requestId) throw pageChanged();
    this.offers.delete(owner);
    const target = getTarget();
    const login = ticket.logins.find((item) => item.id === id);
    if (!target || !login || ticket.key !== target.key || ticket.expires <= Date.now())
      throw pageChanged();

    this.busy = true;
    const abort = new AbortController();
    const current = () =>
      !abort.signal.aborted &&
      this.vault.revision === ticket.revision &&
      getTarget()?.key === ticket.key;
    const onChange = () => {
      if (!current()) abort.abort();
    };
    let stop: (() => void) | undefined;
    let form: Awaited<ReturnType<typeof openSavedLoginForm>>;
    try {
      stop = watch(onChange, () => abort.abort());
      if (!current()) throw pageChanged();
      form = await openSavedLoginForm(target.send, target.origin, target.url, current).catch(
        () => undefined,
      );
      if (!form || !current()) throw pageChanged();
      let password = await this.vault.authenticate(login, ticket.revision, requestId, abort.signal);
      try {
        if (!current() || !(await form.isCurrent().catch(() => false)) || !current())
          throw pageChanged();
        if (!(await form.fill(login.username, password).catch(() => false)))
          throw new Error('SAVED_LOGIN_FILL_FAILED');
      } finally {
        password = '';
      }
    } catch (error) {
      if (abort.signal.aborted) throw pageChanged();
      throw error;
    } finally {
      stop?.();
      this.busy = false;
      await form?.release();
    }
  }
}
