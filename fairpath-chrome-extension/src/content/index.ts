import { getAdapterForUrl } from './adaptors';

const adapter = getAdapterForUrl(window.location.href);

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message.type !== 'string') return;

  if (message.type === 'GET_COMPOSER_TEXT') {
    if (!adapter) {
      sendResponse({ ok: false, error: 'Unsupported site', url: window.location.href });
      return;
    }
    const text = adapter.extractQuestion();
    sendResponse({
      ok: true,
      site: adapter.site,
      defaultModel: adapter.defaultModel,
      text: text ?? '',
      hasComposer: adapter.getComposer() !== null,
      url: window.location.href,
    });
    return;
  }

  if (message.type === 'INSERT_COMPOSER_TEXT') {
    if (!adapter) {
      sendResponse({ ok: false, error: 'Unsupported site' });
      return;
    }
    const composer = adapter.getComposer();
    if (!composer) {
      sendResponse({ ok: false, error: 'Chat input box not found on page' });
      return;
    }
    adapter.insertText(String(message.text ?? ''));
    sendResponse({ ok: true, site: adapter.site });
    return;
  }
});

// Lightweight debounced live sync when user types in the chat composer
if (adapter) {
  let debounceTimer: number | undefined;
  const broadcastDraft = () => {
    window.clearTimeout(debounceTimer);
    debounceTimer = window.setTimeout(() => {
      const text = adapter.extractQuestion();
      chrome.runtime
        .sendMessage({
          type: 'COMPOSER_TEXT_UPDATED',
          site: adapter.site,
          defaultModel: adapter.defaultModel,
          text: text ?? '',
          url: window.location.href,
        })
        .catch(() => {
          // Side panel may be closed — ignore receiving-end errors
        });
    }, 350);
  };

  document.addEventListener('input', broadcastDraft, { passive: true });
}
