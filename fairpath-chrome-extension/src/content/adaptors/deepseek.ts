import {
  type default as ChatAdapter,
  queryLatestElement,
  replaceResponseElement,
  restoreResponseElement,
} from './adaptors';

/**
 * DeepSeek (chat.deepseek.com)
 * - Composer: textarea with placeholder="Message DeepSeek" (and/or adjacent div)
 * - Response: element with class "ds-markdown ds-assistant-message-main-content"
 */
export class DeepSeekAdapter implements ChatAdapter {
  readonly site = 'deepseek' as const;
  readonly defaultModel = 'deepseek/deepseek-v4.1-flash';

  private getTextarea(): HTMLTextAreaElement | null {
    return (
      document.querySelector<HTMLTextAreaElement>('textarea[placeholder*="Message DeepSeek"]') ||
      document.querySelector<HTMLTextAreaElement>('textarea')
    );
  }

  getComposer(): HTMLElement | null {
    const textarea = this.getTextarea();
    if (textarea) return textarea;
    return document.querySelector<HTMLElement>('[placeholder*="Message DeepSeek"]');
  }

  extractQuestion(): string | null {
    const textarea = this.getTextarea();
    if (textarea) {
      const val = (textarea.value || '').trim();
      if (val.length > 0) return val;

      const nextEl = textarea.nextElementSibling;
      if (nextEl instanceof HTMLElement) {
        const siblingText = (nextEl.innerText || nextEl.textContent || '').trim();
        if (siblingText.length > 0) return siblingText;
      }
      const parentDiv = textarea.parentElement?.querySelector<HTMLElement>('div');
      if (parentDiv) {
        const divText = (parentDiv.innerText || parentDiv.textContent || '').trim();
        if (divText.length > 0) return divText;
      }
    }
    return null;
  }

  insertText(text: string): void {
    const textarea = this.getTextarea();
    if (!textarea) return;
    textarea.focus();

    const nativeSetter = Object.getOwnPropertyDescriptor(
      window.HTMLTextAreaElement.prototype,
      'value'
    )?.set;
    if (nativeSetter) {
      nativeSetter.call(textarea, text);
    } else {
      textarea.value = text;
    }

    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    textarea.dispatchEvent(new Event('change', { bubbles: true }));
  }

  getLatestResponseElement(): HTMLElement | null {
    return queryLatestElement([
      '.ds-markdown.ds-assistant-message-main-content',
      '.ds-assistant-message-main-content',
      '.ds-markdown',
    ]);
  }

  extractLatestResponse(): string | null {
    const el = this.getLatestResponseElement();
    const text = el ? (el.innerText || el.textContent || '').trim() : '';
    return text.length > 0 ? text : null;
  }

  replaceLatestResponse(translatedText: string): boolean {
    return replaceResponseElement(this.getLatestResponseElement(), translatedText);
  }

  restoreLatestResponse(): boolean {
    return restoreResponseElement(this.getLatestResponseElement());
  }
}
