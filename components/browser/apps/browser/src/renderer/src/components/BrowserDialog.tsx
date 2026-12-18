import {
  Fragment,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react';
import { Button, Icon, IconButton, type IconName } from './ui';

type Choice = {
  label: string;
  value: string;
  description?: string;
  icon?: IconName;
  tone?: 'danger';
  disabled?: boolean;
};

type DialogOptions = {
  description?: string;
  icon?: IconName;
  signal?: AbortSignal;
  focusCancel?: boolean;
};

type Request = Omit<DialogOptions, 'signal'> & {
  id: number;
  title: string;
  initial?: string;
  credentials?: boolean;
  choices?: Choice[];
  renderForm?: (close: () => void) => ReactNode;
  finish: (value: string | null) => void;
};
let pending: Request | null = null;
let nextDialogId = 0;
const listeners = new Set<() => void>();
function publish() {
  for (const listener of listeners) listener();
}
export async function requestCredentials(
  title: string,
): Promise<{ username: string; password: string } | null> {
  const value = await request({ title, credentials: true });
  return value ? (JSON.parse(value) as { username: string; password: string }) : null;
}
export function requestText(title: string, initial = ''): Promise<string | null> {
  return request({ title, initial });
}
export function requestChoice(
  title: string,
  choices: Choice[],
  options: DialogOptions = {},
): Promise<string | null> {
  return request({ ...options, title, choices });
}
export function requestBrowserForm(
  title: string,
  renderForm: (close: () => void) => ReactNode,
  signal: AbortSignal,
): Promise<void> {
  return request({ title, renderForm, signal }).then(() => undefined);
}
function request({
  signal,
  ...value
}: Omit<Request, 'finish' | 'id'> & { signal?: AbortSignal }): Promise<string | null> {
  if (pending || signal?.aborted) return Promise.resolve(null);
  return new Promise((resolve) => {
    const finish = (result: string | null) => {
      if (pending?.finish !== finish) return;
      signal?.removeEventListener('abort', abort);
      pending = null;
      publish();
      resolve(result);
    };
    const abort = () => finish(null);
    signal?.addEventListener('abort', abort, { once: true });
    pending = { ...value, id: ++nextDialogId, finish };
    publish();
  });
}
export function useBrowserDialogOpen(): boolean {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => pending !== null,
  );
}
export function BrowserDialog() {
  const current = useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => pending,
  );
  if (!current) return null;
  return (
    <Fragment key={current.id}>
      {current.renderForm ? (
        current.renderForm(() => current.finish(null))
      ) : (
        <Dialog request={current} />
      )}
    </Fragment>
  );
}

export function BrowserModal({
  title,
  description,
  icon,
  close,
  closeDisabled,
  className,
  focusCancel,
  children,
}: {
  title: string;
  description?: string;
  icon?: IconName;
  close: () => void;
  closeDisabled?: boolean;
  className?: string;
  focusCancel?: boolean;
  children: ReactNode;
}) {
  const element = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const descriptionId = useId();
  useLayoutEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const dialog = element.current;
    dialog?.showModal();
    const initialFocus = focusCancel
      ? '.browser-dialog-actions button'
      : 'input:not(:disabled), .browser-dialog-choice:not(:disabled), .browser-dialog-actions button';
    dialog?.querySelector<HTMLElement>(initialFocus)?.focus();
    return () => {
      if (dialog?.open) dialog.close?.();
      if (previous?.isConnected) previous.focus();
    };
  }, [focusCancel]);
  return (
    <dialog
      ref={element}
      className={className ? `browser-input-dialog ${className}` : 'browser-input-dialog'}
      aria-labelledby={titleId}
      aria-describedby={description ? descriptionId : undefined}
      data-trusted-overlay="true"
      onCancel={(event) => {
        event.preventDefault();
        if (!closeDisabled) close();
      }}
    >
      <div className="browser-dialog-header">
        {icon && (
          <span className="browser-dialog-mark">
            <Icon name={icon} />
          </span>
        )}
        <div className="browser-dialog-heading">
          <h2 id={titleId}>{title}</h2>
          {description && <p id={descriptionId}>{description}</p>}
        </div>
        <IconButton
          className="browser-dialog-close"
          icon="close"
          label={`Close ${title}`}
          onClick={close}
          type="button"
          disabled={closeDisabled}
        />
      </div>
      {children}
    </dialog>
  );
}

function Dialog({ request }: { request: Request }) {
  const [value, setValue] = useState(request.initial ?? '');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const { finish } = request;
  return (
    <BrowserModal
      title={request.title}
      description={request.description}
      icon={request.icon}
      focusCancel={request.focusCancel}
      close={() => finish(null)}
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (request.title.includes('URL')) {
            try {
              if (!['http:', 'https:'].includes(new URL(value).protocol)) throw new Error();
            } catch {
              setError('Enter a valid HTTP or HTTPS address.');
              return;
            }
          }
          if (value.trim())
            finish(
              request.credentials ? JSON.stringify({ username: value, password }) : value.trim(),
            );
        }}
      >
        {request.choices ? (
          <div className="browser-dialog-choices">
            {request.choices.map((choice, index) => (
              <button
                className={`browser-dialog-choice${choice.tone === 'danger' ? ' browser-dialog-choice-danger' : ''}`}
                key={choice.value}
                type="button"
                disabled={choice.disabled}
                aria-labelledby={`browser-dialog-choice-${index}`}
                aria-describedby={
                  choice.description ? `browser-dialog-choice-description-${index}` : undefined
                }
                onClick={() => finish(choice.value)}
              >
                {choice.icon && (
                  <span className="browser-dialog-choice-icon">
                    <Icon name={choice.icon} />
                  </span>
                )}
                <span className="browser-dialog-choice-copy">
                  <span dir="auto" id={`browser-dialog-choice-${index}`}>
                    {choice.label}
                  </span>
                  {choice.description && (
                    <small id={`browser-dialog-choice-description-${index}`}>
                      {choice.description}
                    </small>
                  )}
                </span>
                <Icon name="chevron-right" className="browser-dialog-choice-chevron" />
              </button>
            ))}
          </div>
        ) : (
          <label>
            {request.credentials ? 'Username' : request.title}
            <input
              autoComplete="off"
              required
              maxLength={
                request.title.includes('URL')
                  ? 8192
                  : /workspace|island/iu.test(request.title)
                    ? 64
                    : 512
              }
              value={value}
              onChange={(event) => setValue(event.target.value)}
            />
          </label>
        )}
        {request.credentials && (
          <label>
            Password
            <input
              type="password"
              autoComplete="off"
              maxLength={2048}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
          </label>
        )}
        {error && <p role="alert">{error}</p>}
        <div className="browser-dialog-actions">
          <Button type="button" onClick={() => finish(null)}>
            Cancel
          </Button>
          {!request.choices && (
            <Button variant="primary" type="submit" disabled={!value.trim()}>
              {request.credentials ? 'Sign in' : 'Save'}
            </Button>
          )}
        </div>
      </form>
    </BrowserModal>
  );
}
