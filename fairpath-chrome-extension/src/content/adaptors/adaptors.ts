export default interface ChatAdapter {
  extractQuestion(): string | null;
  getComposer(): HTMLElement | null;
  insertText(text: string): void;
}