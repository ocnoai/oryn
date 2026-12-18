import { useEffect, useRef, useState } from 'react';
import type { SavedLoginFillOptions } from '../../../shared/saved-logins';
import { BrowserModal, requestBrowserForm, requestChoice } from './BrowserDialog';
import { savedLoginErrorCode } from './SavedPasswordSettings';
import { Button, IconButton } from './ui';

function fillFailure(error: unknown): string | undefined {
  switch (savedLoginErrorCode(error)) {
    case 'SAVED_LOGIN_AUTHENTICATION_CANCELLED':
      return undefined;
    case 'SAVED_LOGINS_UNAVAILABLE':
      return 'Oryn could not access the macOS Keychain. Unlock your Mac and try again.';
    case 'SAVED_LOGIN_AUTHENTICATION_FAILED':
      return 'macOS could not authenticate you. Unlock your Mac and try again.';
    case 'SAVED_LOGIN_NOT_FOUND':
      return 'This login is no longer saved. Check Saved passwords in Browser settings.';
    case 'SAVED_LOGIN_PAGE_CHANGED':
      return 'The login page changed. Go back to its sign-in form and try again.';
    case 'SAVED_LOGIN_BUSY':
      return 'Finish the current authentication prompt and try again.';
    default:
      return 'Check that the sign-in form is still open and try again.';
  }
}

export function SavedPasswordFill({ origin }: { origin: string }) {
  const [eligible, setEligible] = useState(false);
  const [working, setWorking] = useState(false);
  const lifetime = useRef<AbortController>(null);
  const busy = useRef(false);
  const lookup = useRef<Promise<SavedLoginFillOptions | null>>(null);

  const getOptions = () => {
    if (lookup.current) return lookup.current;
    const request = window.browser.getSavedLoginFillOptions().then((options) => {
      if (options?.origin !== origin || !options.logins.length) return null;
      return options;
    });
    lookup.current = request;
    const clear = () => {
      if (lookup.current === request) lookup.current = null;
    };
    void request.then(clear, clear);
    return request;
  };

  useEffect(() => {
    const scope = new AbortController();
    lifetime.current = scope;
    const refresh = async () => {
      if (busy.current || scope.signal.aborted) return;
      const options = await getOptions().catch(() => null);
      if (!scope.signal.aborted && !busy.current) setEligible(Boolean(options));
    };
    void refresh();
    // Login forms can mount shortly after the trusted top-level load indicator settles.
    const delayed = window.setTimeout(() => void refresh(), 750);
    const unsubscribe = window.browser.onBrowserDataChanged(() => void refresh());
    return () => {
      scope.abort();
      window.clearTimeout(delayed);
      unsubscribe();
    };
  }, [origin]);

  const showError = (description: string, signal: AbortSignal) =>
    requestBrowserForm(
      'Could not fill password',
      (close) => (
        <BrowserModal
          title="Could not fill password"
          description={description}
          icon="alert"
          close={close}
        >
          <div className="browser-dialog-actions">
            <Button type="button" onClick={close}>
              Close
            </Button>
          </div>
        </BrowserModal>
      ),
      signal,
    );

  const chooseLogin = async () => {
    const signal = lifetime.current?.signal;
    if (!signal || signal.aborted || busy.current) return;
    busy.current = true;
    setWorking(true);
    try {
      const options = await getOptions();
      if (signal.aborted) return;
      if (!options) {
        await showError('The login form is no longer available on this page.', signal);
        if (!signal.aborted) setEligible(false);
        return;
      }
      const id = await requestChoice(
        'Fill password',
        options.logins.map((login) => ({ label: login.username, value: login.id, icon: 'key' })),
        {
          description: `Choose an account for ${options.origin}. macOS will ask you to authenticate. You submit the form yourself.`,
          icon: 'key',
          signal,
        },
      );
      if (!id || signal.aborted) return;
      await window.browser.fillSavedLogin(options.requestId, id);
    } catch (error) {
      const message = fillFailure(error);
      if (message && !signal.aborted) await showError(message, signal);
    } finally {
      if (!signal.aborted) {
        busy.current = false;
        setWorking(false);
      }
    }
  };

  return eligible ? (
    <IconButton
      className="toolbar-button"
      type="button"
      icon="key"
      label="Fill password"
      aria-haspopup="dialog"
      aria-disabled={working}
      onClick={() => void chooseLogin()}
    />
  ) : null;
}
