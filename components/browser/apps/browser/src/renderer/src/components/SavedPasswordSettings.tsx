import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import {
  normalizeSavedLoginOrigin,
  type SavedLogin,
  type SavedLoginList,
  type SaveSavedLogin,
} from '../../../shared/saved-logins';
import { BrowserModal, requestBrowserForm, requestChoice } from './BrowserDialog';
import { Button } from './ui';

const unavailableMessage = 'Saved passwords are unavailable. Unlock your Mac and try again.';
const unprovisionedMessage =
  'Saved passwords are unavailable in this build. Install an Oryn build with macOS Keychain provisioning to use them.';

export function savedLoginErrorCode(error: unknown): string | undefined {
  return /\b(?:INVALID_SAVED_LOGIN|SAVED_LOGINS?_[A-Z_]+)\b/u.exec(String(error))?.[0];
}

export function SavedPasswordSettings() {
  const [snapshot, setSnapshot] = useState<SavedLoginList>();
  const [feedback, setFeedback] = useState<{ message: string; error?: boolean }>();
  const [removing, setRemoving] = useState(false);
  const scope = useRef<AbortController>(null);
  const listGeneration = useRef(0);
  const addButton = useRef<HTMLButtonElement>(null);

  const refresh = async (signal: AbortSignal) => {
    const generation = ++listGeneration.current;
    const next = await window.browser
      .listSavedLogins()
      .catch((): SavedLoginList => ({ available: false, logins: [] }));
    if (!signal.aborted && generation === listGeneration.current) setSnapshot(next);
  };

  useEffect(() => {
    const lifetime = new AbortController();
    scope.current = lifetime;
    void refresh(lifetime.signal);
    const unsubscribe = window.browser.onBrowserDataChanged(() => void refresh(lifetime.signal));
    return () => {
      lifetime.abort();
      unsubscribe();
    };
  }, []);

  const openEditor = (target?: SavedLogin) => {
    const signal = scope.current?.signal;
    if (!signal || signal.aborted || !snapshot?.available) return;
    setFeedback(undefined);
    const title = target ? 'Replace password' : 'Add login';
    void requestBrowserForm(
      title,
      (close) => (
        <SavedPasswordEditor
          title={title}
          logins={snapshot.logins}
          target={target}
          signal={signal}
          close={close}
          onSaved={(replaced) => {
            setFeedback({ message: replaced ? 'Password replaced.' : 'Login saved.' });
            void refresh(signal);
          }}
          onUnavailable={() => {
            ++listGeneration.current;
            setSnapshot({ available: false, logins: [] });
          }}
          onConflict={(exists) => {
            setFeedback({
              message: exists
                ? 'This login already exists. Use Replace password to update it.'
                : 'This login has already been removed.',
              error: true,
            });
            void refresh(signal);
          }}
        />
      ),
      signal,
    );
  };

  const remove = async (login: SavedLogin) => {
    const signal = scope.current?.signal;
    if (!signal || signal.aborted) return;
    setFeedback(undefined);
    const answer = await requestChoice(
      'Delete saved login?',
      [{ label: 'Delete login', value: login.id, icon: 'trash', tone: 'danger' }],
      {
        description: `Delete the saved login for ${login.username} at ${login.origin} from this Mac.`,
        focusCancel: true,
        signal,
      },
    );
    if (answer !== login.id || signal.aborted) return;
    setRemoving(true);
    try {
      await window.browser.removeSavedLogin(login.id);
      if (!signal.aborted) setFeedback({ message: 'Login deleted.' });
    } catch (error) {
      if (signal.aborted) return;
      const code = savedLoginErrorCode(error);
      const message =
        code === 'SAVED_LOGIN_NOT_FOUND'
          ? 'This login has already been removed.'
          : 'Oryn could not delete this login. Try again.';
      setFeedback({ message, error: true });
    } finally {
      if (!signal.aborted) {
        setRemoving(false);
        void refresh(signal);
        window.requestAnimationFrame(() => {
          if (!signal.aborted) addButton.current?.focus();
        });
      }
    }
  };

  return (
    <section className="settings-grid" aria-label="Saved passwords">
      <h3>Saved passwords</h3>
      <p>Logins you add here are stored in the macOS Keychain on this Mac.</p>
      {!snapshot && <p role="status">Checking saved passwords…</p>}
      {snapshot?.reason === 'unprovisioned' ? (
        <p role="alert">{unprovisionedMessage}</p>
      ) : snapshot && !snapshot.available ? (
        <>
          <p role="alert">{unavailableMessage}</p>
          <Button
            type="button"
            onClick={() => {
              const signal = scope.current?.signal;
              if (!signal) return;
              setFeedback(undefined);
              setSnapshot(undefined);
              void refresh(signal);
            }}
          >
            Try again
          </Button>
        </>
      ) : null}
      {snapshot?.available && (
        <>
          <Button
            ref={addButton}
            type="button"
            icon="plus"
            disabled={removing}
            onClick={() => openEditor()}
          >
            Add login
          </Button>
          {snapshot.logins.length === 0 ? (
            <p>No saved logins yet.</p>
          ) : (
            <ul className="saved-password-list" aria-label="Saved logins">
              {snapshot.logins.map((login) => (
                <li key={login.id}>
                  <SavedLoginDetails site={login.origin} username={login.username} />
                  <div className="saved-password-actions">
                    <Button
                      type="button"
                      size="sm"
                      aria-label={`Replace password for ${login.username} at ${login.origin}`}
                      disabled={removing}
                      onClick={() => openEditor(login)}
                    >
                      Replace password
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      aria-label={`Delete login for ${login.username} at ${login.origin}`}
                      disabled={removing}
                      onClick={() => void remove(login)}
                    >
                      Delete login
                    </Button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      {feedback && <p role={feedback.error ? 'alert' : 'status'}>{feedback.message}</p>}
    </section>
  );
}

type LoginReview = Omit<SaveSavedLogin, 'password'>;

function SavedPasswordEditor({
  title,
  target,
  logins,
  signal,
  close,
  onSaved,
  onUnavailable,
  onConflict,
}: {
  title: string;
  target?: SavedLogin;
  logins: SavedLogin[];
  signal: AbortSignal;
  close: () => void;
  onSaved: (replaced: boolean) => void;
  onUnavailable: () => void;
  onConflict: (exists: boolean) => void;
}) {
  const siteRef = useRef<HTMLInputElement>(null);
  const usernameRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  const reviewRef = useRef<HTMLDivElement>(null);
  const [review, setReview] = useState<LoginReview>();
  const [error, setError] = useState('');
  const submitting = useRef(false);
  const [saving, setSaving] = useState(false);

  useLayoutEffect(() => {
    const field = passwordRef.current;
    return () => {
      if (field) field.value = '';
    };
  }, []);
  useLayoutEffect(() => {
    if (review) reviewRef.current?.focus();
  }, [review]);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const field = passwordRef.current;
    if (!field || submitting.current || signal.aborted) return;
    setError('');
    if (!review) {
      const site = normalizeSavedLoginOrigin(target?.origin ?? siteRef.current?.value ?? '');
      const username = target?.username ?? usernameRef.current?.value ?? '';
      if (!site) {
        setError('Enter an HTTPS site address, such as https://example.com.');
        siteRef.current?.focus();
      } else if (
        !username.trim() ||
        /[\p{Cc}\p{Cf}]/u.test(username) ||
        new TextEncoder().encode(username).byteLength > 512
      ) {
        setError('Enter a username of up to 512 bytes without control characters.');
        usernameRef.current?.focus();
      } else if (!field.value) {
        setError('Enter a password.');
        field.focus();
      } else {
        const existing =
          target ?? logins.find((login) => login.origin === site && login.username === username);
        setReview({ site, username, replaceId: existing?.id });
      }
      return;
    }
    submitting.current = true;
    setSaving(true);
    try {
      await saveAndClearPassword(field, review);
      if (signal.aborted) return;
      onSaved(Boolean(review.replaceId));
      close();
    } catch (cause) {
      if (signal.aborted) return;
      const code = savedLoginErrorCode(cause);
      if (code === 'SAVED_LOGINS_UNAVAILABLE') {
        onUnavailable();
        close();
      } else if (code === 'SAVED_LOGIN_EXISTS' || code === 'SAVED_LOGIN_NOT_FOUND') {
        onConflict(code === 'SAVED_LOGIN_EXISTS');
        close();
      } else {
        setReview(undefined);
        setError('Oryn could not save this login. Check the details and re-enter the password.');
      }
    } finally {
      if (!signal.aborted) {
        submitting.current = false;
        setSaving(false);
      }
    }
  };

  return (
    <BrowserModal title={title} icon="key" close={close}>
      <form autoComplete="off" noValidate onSubmit={(event) => void submit(event)}>
        {target && !review && <SavedLoginDetails site={target.origin} username={target.username} />}
        <div className="saved-password-fields" hidden={Boolean(review)}>
          {!target && (
            <>
              <label>
                HTTPS site
                <input ref={siteRef} type="url" maxLength={2048} spellCheck={false} required />
              </label>
              <label>
                Username
                <input ref={usernameRef} maxLength={512} spellCheck={false} required />
              </label>
            </>
          )}
          <label>
            {target ? 'New password' : 'Password'}
            <input
              ref={passwordRef}
              type="password"
              autoComplete="new-password"
              maxLength={4096}
              onCopy={(event) => event.preventDefault()}
              onCut={(event) => event.preventDefault()}
              onDragStart={(event) => event.preventDefault()}
              required
            />
          </label>
        </div>
        {review && (
          <div className="saved-password-review" ref={reviewRef} tabIndex={-1}>
            <p>
              {review.replaceId
                ? 'Replace the password for this saved login?'
                : 'Save this login on this Mac?'}
            </p>
            <SavedLoginDetails site={review.site} username={review.username} />
          </div>
        )}
        {error && <p role="alert">{error}</p>}
        <div className="browser-dialog-actions">
          <Button type="button" onClick={close}>
            Cancel
          </Button>
          <Button type="submit" variant="primary" disabled={saving}>
            {saving
              ? 'Saving…'
              : review
                ? review.replaceId
                  ? 'Replace password'
                  : 'Save login'
                : 'Review login'}
          </Button>
        </div>
      </form>
    </BrowserModal>
  );
}

export function SavedLoginDetails({ site, username }: { site: string; username: string }) {
  return (
    <dl className="saved-password-account">
      <dt>Site</dt>
      <dd dir="ltr">{site}</dd>
      <dt>Account</dt>
      <dd>
        <bdi>{username}</bdi>
      </dd>
    </dl>
  );
}

function saveAndClearPassword(field: HTMLInputElement, review: LoginReview): Promise<void> {
  const password = field.value;
  field.value = '';
  return window.browser.saveSavedLogin({ ...review, password });
}
