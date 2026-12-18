export type SavedLoginDocumentCommand = (
  method: string,
  params?: Record<string, unknown>,
) => Promise<unknown>;

export interface SavedLoginForm {
  isCurrent(): Promise<boolean>;
  fill(username: string, password: string): Promise<boolean>;
  release(): Promise<void>;
}

/** Runs in a private Chromium world. The returned object is tied to this document and these nodes. */
export function captureLoginForm(origin: string, committedURL: string) {
  const documentMatches = () =>
    window.top === window &&
    window.isSecureContext &&
    window.origin === origin &&
    location.href === committedURL &&
    document.visibilityState === 'visible';

  function visibleInput(input: HTMLInputElement): boolean {
    return (
      !input.matches(':disabled, [readonly], [inert] *, [hidden] *') &&
      input.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
      input.getClientRects().length > 0
    );
  }

  function findForm() {
    if (!documentMatches() || document.forms.length > 128) return null;
    let result: {
      form: HTMLFormElement;
      username: HTMLInputElement;
      password: HTMLInputElement;
      action: string;
    } | null = null;
    for (const form of document.forms) {
      if (form.elements.length > 256) return null;
      const inputs = Array.from(form.elements).filter(
        (element): element is HTMLInputElement => element instanceof HTMLInputElement,
      );
      const passwords = inputs.filter((input) => input.type === 'password');
      if (!passwords.some(visibleInput)) continue;

      const password = passwords[0];
      if (
        result ||
        passwords.length !== 1 ||
        !password ||
        !form.contains(password) ||
        password.autocomplete.toLowerCase().split(/\s+/u).includes('new-password') ||
        password.value !== '' ||
        form.method !== 'post' ||
        (form.target && form.target.toLowerCase() !== '_self') ||
        document.querySelector('base[target]') ||
        Array.from(form.elements).some((element) =>
          element.matches('[formaction], [formmethod], [formtarget]'),
        )
      )
        return null;

      const destination = new URL(form.action, document.baseURI);
      if (
        destination.protocol !== 'https:' ||
        destination.origin !== origin ||
        destination.username ||
        destination.password
      )
        return null;

      const candidates = inputs.filter(
        (input) =>
          (input.type === 'text' || input.type === 'email') &&
          form.contains(input) &&
          visibleInput(input),
      );
      const preferred = candidates.filter((input) =>
        input.autocomplete.toLowerCase().split(/\s+/u).includes('username'),
      );
      const usernames = preferred.length ? preferred : candidates;
      if (usernames.length !== 1 || !usernames[0]) return null;
      result = { form, username: usernames[0], password, action: destination.href };
    }
    return result;
  }

  const original = findForm();
  if (!original) return null;

  const isCurrent = () => {
    const current = findForm();
    return (
      current !== null &&
      current.form === original.form &&
      current.username === original.username &&
      current.password === original.password &&
      current.action === original.action
    );
  };

  return {
    isCurrent,
    fill(username: string, password: string) {
      if (!isCurrent() || (original.username.value && original.username.value !== username))
        return false;
      // Use the isolated world's native setter so page overrides cannot intercept delivery.
      const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
      if (!setValue) return false;
      setValue.call(original.username, username);
      setValue.call(original.password, password);
      original.username.dispatchEvent(new Event('input', { bubbles: true }));
      original.password.dispatchEvent(new Event('input', { bubbles: true }));
      return true;
    },
  };
}

function resultOf(value: unknown): { objectId?: string; value?: unknown } | undefined {
  const response = value as {
    exceptionDetails?: unknown;
    result?: { objectId?: string; value?: unknown };
  } | null;
  return response?.exceptionDetails ? undefined : response?.result;
}

export async function openSavedLoginForm(
  send: SavedLoginDocumentCommand,
  origin: string,
  url: string,
  current: () => boolean,
): Promise<SavedLoginForm | undefined> {
  const tree = (await send('Page.getFrameTree')) as {
    frameTree?: { frame?: { id?: string; url?: string; securityOrigin?: string } };
  };
  const frame = tree.frameTree?.frame;
  if (
    !frame?.id ||
    frame.url !== url.split('#')[0] ||
    frame.securityOrigin !== origin ||
    !current()
  )
    return undefined;
  const world = (await send('Page.createIsolatedWorld', {
    frameId: frame.id,
    worldName: 'oryn:saved-login-fill',
  })) as { executionContextId?: number };
  if (!Number.isInteger(world.executionContextId) || !current()) return undefined;
  const handle = resultOf(
    await send('Runtime.evaluate', {
      contextId: world.executionContextId,
      expression: `(${captureLoginForm.toString()})(${JSON.stringify(origin)}, ${JSON.stringify(url)})`,
      timeout: 1000,
      silent: true,
    }),
  )?.objectId;
  if (typeof handle !== 'string') return undefined;
  const release = async () => {
    await send('Runtime.releaseObject', { objectId: handle }).catch(() => undefined);
  };
  if (!current()) {
    await release();
    return undefined;
  }
  const invoke = async (functionDeclaration: string, values: string[] = []) => {
    if (!current()) return false;
    return (
      resultOf(
        await send('Runtime.callFunctionOn', {
          objectId: handle,
          functionDeclaration,
          arguments: values.map((value) => ({ value })),
          returnByValue: true,
          silent: true,
        }),
      )?.value === true
    );
  };
  return {
    isCurrent: () => invoke('function () { return this.isCurrent(); }'),
    fill: (username, password) =>
      invoke('function (username, password) { return this.fill(username, password); }', [
        username,
        password,
      ]),
    release,
  };
}
