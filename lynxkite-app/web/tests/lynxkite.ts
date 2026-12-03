// Shared testing utilities.
import { expect, type Locator, type Page } from "@playwright/test";

// Mirrors the "id" filter.
export function toId(x: string) {
  return x.toLowerCase().replace(/[ !?,./]/g, "-");
}

export const ROOT = "automated-tests";
const PRIMARY_MODIFIER = process.platform === "darwin" ? "Meta" : "Control";

export class Workspace {
  readonly page: Page;
  name: string;

  constructor(page: Page, workspaceName: string) {
    this.page = page;
    this.name = workspaceName;
  }

  // Starts with a brand new workspace.
  static async empty(page: Page, workspaceName: string): Promise<Workspace> {
    const splash = await Splash.open(page);
    await expect(splash.currentFolder()).toHaveText("testing sandbox");
    await splash.deleteEntryIfExists(workspaceName);
    return await splash.createWorkspace(workspaceName);
  }

  async openBar() {
    const toggle = this.page.getByRole("button", { name: "Show toolbar" });
    // Wait for the toolbar to render, either collapsed (toggle) or open (tabs).
    await expect(toggle.or(this.page.getByRole("tab", { name: "Others" }))).toBeVisible();
    if (await toggle.isVisible()) {
      await toggle.click();
    }
  }

  async openMore() {
    await this.openBar();
    await this.page.getByRole("tab", { name: "Others" }).click();
  }

  async toggleSettingsPanel() {
    await this.openMore();
    const envSelect = this.page.locator('select[name="workspace-env"]');
    if (!(await envSelect.isVisible())) {
      await this.page.locator('[data-tooltip-content*="Settings:"] button').click();
    }
  }

  async getEnvs() {
    // Return all available workspace environments
    await this.toggleSettingsPanel();
    const envs = this.page.locator('select[name="workspace-env"] option');
    await expect(envs).not.toHaveCount(0);
    const names = await envs.allInnerTexts();
    await this.toggleSettingsPanel();
    return names;
  }

  async setEnv(env: string) {
    await this.toggleSettingsPanel();
    await this.page.locator('select[name="workspace-env"]').selectOption(env);
    await this.toggleSettingsPanel();
  }

  async groupSelection() {
    await this.openMore();
    await this.page.locator('button[name="groupBtn"]').click();
  }

  async ungroupSelection() {
    await this.openMore();
    await this.page.locator('button[name="ungroupBtn"]').click();
  }

  async getNodeParentId(nodeId: string): Promise<string | undefined> {
    return this.page.evaluate((id) => {
      const el = document.querySelector(`[data-id="${CSS.escape(id)}"]`);
      if (!el) return undefined;
      const key = Object.keys(el).find((k) => k.startsWith("__reactFiber$"));
      if (!key) return undefined;
      let fiber = (el as any)[key];
      while (fiber) {
        if (fiber.memoizedProps?.id === id && "parentId" in fiber.memoizedProps) {
          return fiber.memoizedProps.parentId || undefined;
        }
        fiber = fiber.child;
      }
      return undefined;
    }, nodeId);
  }

  async expectCurrentWorkspaceIs(name: string) {
    await expect(this.page).toHaveTitle(new RegExp(name));
  }

  async waitForNodesToLoad() {
    // This method should be used only on non empty workspaces
    await this.page.locator(".react-flow__nodes").waitFor();
    await this.page.locator(".react-flow__node").first().waitFor();
  }

  async openBoxPanel() {
    await this.openBar();
    const search = this.page.locator(".boxes-panel .node-search input");
    if (!(await search.isVisible())) {
      await this.page.locator('[data-tooltip-content*="Boxes:"] button').click();
    }
    await expect(search).toBeVisible();
  }

  async closeBoxPanel() {
    await this.page.getByRole("tab", { name: "Others" }).click();
    await expect(this.page.locator(".boxes-panel")).not.toBeVisible();
  }

  async addBox(boxName: string) {
    // TODO: Support passing box parameters.
    const allBoxes = await this.getBoxes().all();
    await this.openBoxPanel();
    const parts = boxName.split(" › ");
    for (const part of parts) {
      // Allow for category counts at the end.
      const re = new RegExp(`^${part.trim()}\\s*\\d*`);
      await this.page.locator(".boxes-panel .node-search").getByText(re).click();
    }
    await expect(this.getBoxes()).toHaveCount(allBoxes.length + 1);
    // Closing the panel resets its category navigation for the next box.
    await this.closeBoxPanel();
  }

  async getCatalog() {
    await this.openBoxPanel();
    const results = this.page.locator(".boxes-panel .node-search .matches .search-result-op");
    await expect(results.first()).toBeVisible();
    const catalog = await results.allInnerTexts();
    await this.closeBoxPanel();
    return catalog;
  }

  async selectBox(boxId: string) {
    const box = this.getBox(boxId);
    // Click on the resizer, so we don't click on any parameters by accident.
    await box.locator(".react-flow__resize-control.handle").click();
    await expect(box).toHaveClass(/selected/);
  }
  async selectBoxes(boxIds: string[]) {
    // Unselect any previously selected boxes by pressing Escape first,
    // then select the boxes one by one while holding Control.
    await this.page.keyboard.press("Escape");
    for (const boxId of boxIds) {
      await this.getBox(boxId)
        .locator(".react-flow__resize-control.handle")
        .click({ modifiers: ["Control"] });
      await expect(this.getBox(boxId)).toHaveClass(/selected/);
    }
  }

  async deleteBoxes(boxIds: string[]) {
    for (const boxId of boxIds) {
      await this.selectBox(boxId);
      await this.page.keyboard.press("Backspace");
      await expect(this.getBox(boxId)).not.toBeVisible();
    }
  }

  getBox(boxId: string) {
    return this.page.locator(`[data-id="${boxId}"]`);
  }
  boxByTitle(title: string): Box {
    const titleLocator = this.page.getByText(title, { exact: true });
    const nodeLocator = this.page.locator(".lynxkite-node", { has: titleLocator });
    return new Box(this.page, nodeLocator);
  }

  getBoxes() {
    return this.page.locator(".react-flow__node");
  }

  getBoxHandle(boxId: string, pos: string) {
    return this.page.locator(`.connectable[data-nodeid="${boxId}"][data-handlepos="${pos}"]`);
  }

  async moveBox(
    boxId: string,
    offset?: { offsetX: number; offsetY: number },
    targetPosition?: { x: number; y: number },
  ) {
    // Move a box around, it is a best effort operation, the exact target position may not be reached
    const box = await this.getBox(boxId).locator(".title").boundingBox();
    if (!box) {
      return;
    }
    const boxCenterX = box.x + box.width / 2;
    const boxCenterY = box.y + box.height / 2;
    await this.page.mouse.move(boxCenterX, boxCenterY);
    await this.page.mouse.down();
    if (targetPosition) {
      await this.page.mouse.move(targetPosition.x, targetPosition.y);
    } else if (offset) {
      // Without steps the movement is too fast and the box is not dragged. The more steps,
      // the better the movement is captured
      await this.page.mouse.move(boxCenterX + offset.offsetX, boxCenterY + offset.offsetY, {
        steps: 5,
      });
    }
    await this.page.mouse.up();
  }
  async copySelection() {
    await this.page.keyboard.press(`${PRIMARY_MODIFIER}+c`);
  }
  async pasteSelection() {
    await this.page.keyboard.press(`${PRIMARY_MODIFIER}+v`);
  }
  async cutSelection() {
    await this.page.keyboard.press(`${PRIMARY_MODIFIER}+x`);
  }

  async undo() {
    await this.page.keyboard.press(`${PRIMARY_MODIFIER}+z`);
  }

  async redo() {
    await this.page.keyboard.press(`${PRIMARY_MODIFIER}+y`);
  }

  async tryToConnectBoxes(sourceId: string, targetId: string) {
    const sourceHandle = this.getBoxHandle(sourceId, "right");
    const targetHandle = this.getBoxHandle(targetId, "left");
    await expect(sourceHandle).toBeVisible();
    await expect(targetHandle).toBeVisible();
    await sourceHandle.hover();
    await this.page.mouse.down();
    await targetHandle.hover();
    await this.page.mouse.up();
    await expect(
      this.page.locator(`.react-flow__edge[aria-label="Edge from ${sourceId} to ${targetId}"]`),
    ).toBeAttached({ timeout: 1000 });
  }
  async connectBoxes(sourceId: string, targetId: string) {
    // The method above is unreliable. I gave up after a lot of debugging and added these retries.
    while (true) {
      try {
        await this.tryToConnectBoxes(sourceId, targetId);
        return;
      } catch (_) {}
    }
  }

  async execute(opts?: object) {
    const request = this.page.waitForResponse(/api[/]execute_workspace/, opts);
    await this.page.keyboard.press("r");
    await request;
  }

  async expectErrorFree(opts?: { timeout?: number }) {
    await expect(this.getBoxes().locator(".error")).toHaveCount(0, opts);
  }

  async close() {
    await this.openBar();
    await this.page.getByRole("link", { name: "close" }).click();
  }
}

export class Box {
  readonly page;
  readonly locator;
  constructor(page: Page, locator: Locator) {
    this.page = page;
    this.locator = locator;
  }
  getParameter(name: string) {
    return this.locator.getByLabel(name);
  }
  async expectParameterOptions(parameter: string, options: string[]) {
    const param = this.getParameter(parameter);
    const optionsLocator = param.locator("option");
    await expect(optionsLocator).toHaveText(options);
  }
}

export class Splash {
  page: Page;
  root: Locator;

  constructor(page: Page) {
    this.page = page;
    this.root = page.locator("#splash");
  }

  // Opens the LynxKite directory browser in the root.
  static async openRoot(page: Page): Promise<Splash> {
    await page.goto("/");
    await page.evaluate(() => {
      window.sessionStorage.clear();
      window.localStorage.clear();
      window.localStorage.setItem("lynxkite-delete-confirmation", "false");
    });
    await page.reload();
    const splash = new Splash(page);
    await splash.loaded();
    return splash;
  }

  // Opens the testing sandbox. Most tests should operate here.
  static async open(page: Page): Promise<Splash> {
    const splash = await Splash.openRoot(page);
    await splash.enterSandbox();
    return splash;
  }

  async loaded() {
    await expect(this.page.locator(".entry").first()).toBeVisible();
  }

  async enterSandbox() {
    await this.getEntry("testing sandbox").click();
    await expect(this.page.locator(".current-folder")).toHaveText("testing sandbox");
  }

  workspace(name: string) {
    return this.page.getByRole("link", { name: name, exact: true });
  }

  getEntry(name: string) {
    return this.page.locator(".entry").filter({ hasText: name });
  }

  async createWorkspace(name: string) {
    await this.page.getByRole("button", { name: "New workspace" }).click();
    const nameBox = getVisibleModal(this.page).locator("input");
    await nameBox.fill(name);
    await nameBox.press("Enter");
    const ws = new Workspace(this.page, name);
    await ws.setEnv("LynxKite Graph Analytics");
    await expect(ws.getBoxes()).toHaveCount(0);
    return ws;
  }

  async openWorkspace(name: string) {
    await this.workspace(name).click();
    return new Workspace(this.page, name);
  }

  async createFolder(folderName: string) {
    await this.page.getByRole("button", { name: "New folder" }).click();
    const nameBox = getVisibleModal(this.page).locator("input");
    await nameBox.fill(folderName);
    await nameBox.press("Enter");
  }

  async openFolder(folderName: string) {
    await this.getEntry(folderName).locator("a").click();
  }

  async deleteEntry(entryName: string) {
    const entry = this.getEntry(entryName);
    await entry.locator(".entry-actions-button").click();
    await entry.locator("button").filter({ hasText: "Delete" }).click();
    await expect(this.getEntry(entryName)).not.toBeVisible();
  }

  async deleteEntryIfExists(entryName: string) {
    const entry = this.getEntry(entryName);
    const count = await entry.count();
    if (count > 0) {
      await this.deleteEntry(entryName);
    }
  }

  async renameEntry(entryName: string, newName: string) {
    const entry = this.getEntry(entryName);
    await entry.locator(".entry-actions-button").click();
    await entry.locator("button").filter({ hasText: "Rename" }).click();
    const input = getVisibleModal(this.page).locator("input");
    await input.fill(newName);
    await input.press("Enter");
    await expect(this.getEntry(newName)).toBeVisible();
  }

  currentFolder() {
    return this.page.locator(".current-folder");
  }

  async toParent() {
    const breadcrumbLinks = this.page.locator(".breadcrumbs a");
    const linkCount = await breadcrumbLinks.count();
    await breadcrumbLinks.nth(linkCount - 1).click();
  }

  async goHome() {
    await this.page.getByRole("link", { name: "home" }).click();
    await this.enterSandbox();
  }
}

function getVisibleModal(page: Page) {
  return page.locator(".modal[open]");
}
