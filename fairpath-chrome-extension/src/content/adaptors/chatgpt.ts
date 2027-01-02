import {
  type default as ChatAdapter,
  extractParagraphText,
  insertParagraphText,
  queryLatestElement,
  replaceResponseElement,
  restoreResponseElement,
} from './adaptors';

/**
 * ChatGPT (chatgpt.com / chat.openai.com)
 * - Composer: div with aria-label="Ask ChatGPT" and role="textbox" containing <p>
 * - Response: <div class="markdown prose ..."> inside [data-message-author-role="assistant"]
 */
export class ChatGPTAdapter implements ChatAdapter {
  readonly site = 'chatgpt' as const;
  readonly defaultModel = 'openai/gpt-4o-mini';

  getComposer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>('div[role="textbox"][aria-label*="Ask ChatGPT"]') ||
      document.querySelector<HTMLElement>('div#prompt-textarea[role="textbox"]') ||
      document.querySelector<HTMLElement>('div#prompt-textarea[contenteditable="true"]') ||
      document.querySelector<HTMLElement>('div[role="textbox"][contenteditable="true"]')
    );
  }

  extractQuestion(): string | null {
    return extractParagraphText(this.getComposer());
  }

  insertText(text: string): void {
    insertParagraphText(this.getComposer(), text);
  }

  getLatestResponseElement(): HTMLElement | null {
    return queryLatestElement([
      '[data-message-author-role="assistant"] div.markdown.prose',
      '[data-message-author-role="assistant"] div.markdown',
      '[data-message-author-role="assistant"]',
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
