async function configureSidePanel() {
  try {
    await chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
  } catch (err) {
    console.error('[FairPath] Failed to set side panel behavior:', err);
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  await configureSidePanel();
});

chrome.runtime.onStartup.addListener(async () => {
  await configureSidePanel();
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command !== 'open_side_panel') return;
  try {
    const win = await chrome.windows.getCurrent();
    if (win.id !== undefined) {
      await chrome.sidePanel.open({ windowId: win.id });
    }
  } catch (err) {
    console.error('[FairPath] Failed to open side panel via command:', err);
  }
});
