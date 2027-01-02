import { type default as ChatAdapter, extractParagraphText, insertParagraphText } from './adaptors';

/**
 * ChatGPT (chatgpt.com / chat.openai.com)
 * - Conversation & root: div with aria-label="Ask ChatGPT" and role="textbox" containing <p>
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
}
