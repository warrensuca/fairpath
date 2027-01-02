import { type default as ChatAdapter, extractParagraphText, insertParagraphText } from './adaptors';

/**
 * Gemini (gemini.google.com)
 * - In conversation: div with aria-label="Enter a prompt for Gemini" / data-placeholder="Ask Gemini" and class "ql-editor" containing <p>
 * - At root: div with class "ql-editor" containing <p>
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
}
