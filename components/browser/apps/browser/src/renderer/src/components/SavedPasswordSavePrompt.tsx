import type { SavedLoginSaveOffer } from '../../../shared/saved-logins';
import { BrowserModal } from './BrowserDialog';
import { SavedLoginDetails, savedLoginErrorCode } from './SavedPasswordSettings';
import { Button } from './ui';

export function savePasswordOfferFailure(error: unknown): string {
  switch (savedLoginErrorCode(error)) {
    case 'SAVED_LOGINS_UNAVAILABLE':
      return 'Oryn could not access macOS Keychain. Unlock your Mac and sign in again to retry.';
    case 'SAVED_LOGIN_EXISTS':
      return 'This login is already saved. You can update it in Settings → Saved passwords.';
    case 'SAVED_LOGIN_PAGE_CHANGED':
      return 'The sign-in page changed. Sign in again to get a new save prompt.';
    default:
      return 'Oryn could not save this password. Sign in again to retry.';
  }
}

export function SavedPasswordSavePrompt({
  offer,
  saving,
  error,
  onSave,
  onDismiss,
}: {
  offer: SavedLoginSaveOffer;
  saving: boolean;
  error?: string;
  onSave: () => void;
  onDismiss: () => void;
}) {
  return (
    <BrowserModal
      key={error ? 'failure' : 'offer'}
      title={error ? 'Could not save password' : 'Save password?'}
      description={error ? undefined : 'Save this login to macOS Keychain.'}
      icon="key"
      className="saved-password-offer"
      close={onDismiss}
      closeDisabled={saving}
      focusCancel
    >
      <SavedLoginDetails site={offer.origin} username={offer.username} />
      {error && <p role="alert">{error}</p>}
      <div className="browser-dialog-actions">
        <Button type="button" onClick={onDismiss} disabled={saving}>
          {error ? 'Close' : 'Not now'}
        </Button>
        {!error && (
          <Button type="button" variant="primary" onClick={onSave} disabled={saving}>
            {saving ? 'Saving…' : 'Save'}
          </Button>
        )}
      </div>
    </BrowserModal>
  );
}
