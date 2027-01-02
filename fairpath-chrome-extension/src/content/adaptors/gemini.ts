import {
  type default as ChatAdapter,
  extractParagraphText,
  insertParagraphText,
  queryLatestElement,
  replaceResponseElement,
  restoreResponseElement,
} from './adaptors';

/**
 * Gemini (gemini.google.com)
 * - Composer: div.ql-editor (with aria-label="Enter a prompt for Gemini" in convo, or div.ql-editor at root)
 * - Response: div with id containing "model-response-message" or class containing "model-response-message-content"
 */
export class GeminiAdapter implements ChatAdapter {
  readonly site = 'gemini' as const;
  readonly defaultModel = 'gemini/gemini-3.5-flash-lite';

  getComposer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>(
        'div.ql-editor[aria-label="Enter a prompt for Gemini"][data-placeholder="Ask Gemini"]'
      ) ||
      document.querySelector<HTMLElement>('div.ql-editor[aria-label="Enter a prompt for Gemini"]') ||
      document.querySelector<HTMLElement>('div.ql-editor[data-placeholder="Ask Gemini"]') ||
      document.querySelector<HTMLElement>('div.ql-editor')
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
      'div[id*="model-response-message"]',
      '[class*="model-response-message-content"]',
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
