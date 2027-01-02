import type ChatAdapter from './adaptors';

/**
 * DeepSeek (chat.deepseek.com)
 * - Conversation & root: textarea with placeholder="Message DeepSeek" (and/or its sibling/child div)
 */
export class DeepSeekAdapter implements ChatAdapter {
  readonly site = 'deepseek' as const;
  readonly defaultModel = 'gemini/gemini-3.5-flash-lite';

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
      // 1. Standard textarea value
      const val = (textarea.value || '').trim();
      if (val.length > 0) return val;

      // 2. Fallback: mirror/sibling div directly under the textarea's container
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

    // Use native value setter so React controlled <textarea> picks up the change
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
}
