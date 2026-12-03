// Test the execution of the example workspaces
import type { Page } from "@playwright/test";
import { expect, test } from "@playwright/test";
import { Splash } from "./lynxkite";

const WORKSPACES = ["Airlines demo", "Image processing", "NetworkX demo"];

async function openWorkspace(page: Page, name: string) {
  const splash = await Splash.openRoot(page);
  await splash.openFolder("Basic examples");
  const ws = await splash.openWorkspace(name);
  await ws.waitForNodesToLoad();
  await ws.expectCurrentWorkspaceIs(name);
  return ws;
}

for (const name of WORKSPACES) {
  test(name, async ({ page }) => {
    const ws = await openWorkspace(page, name);
    await ws.execute();
    await ws.expectErrorFree();
  });
}

test("Operation and parameter docs show in tooltips", async ({ page }) => {
  const ws = await openWorkspace(page, "Multi-output demo");
  const box = ws.boxByTitle("Multi-output example");
  const tooltip = page.locator("#tooltip-global");

  await box.locator.locator(".title").hover();
  await expect(tooltip).toBeVisible();
  await expect(tooltip).toContainText(
    "Returns two outputs. Also demonstrates Numpy-style docstrings.",
  );
  await tooltip.hover();
  await page.waitForTimeout(400);
  await expect(tooltip).toBeVisible();

  await box.locator.locator(".param-name").filter({ hasText: "a limit" }).hover();
  await expect(tooltip).toBeVisible();
  await expect(tooltip).toContainText('Number of elements in output "one".');
});

test("Model use", async ({ page }) => {
  test.setTimeout(60000);
  const ws = await openWorkspace(page, "Model use");
  await ws.execute({ timeout: 60000 }); // Actually trains the model.
  await ws.expectErrorFree();
  let b = ws.boxByTitle("Train/test split");
  await b.expectParameterOptions("table name", ["records", ""]);
  b = ws.boxByTitle("Train model");
  await b.expectParameterOptions("model name", ["model", ""]);
  b = ws.boxByTitle("View vectors");
  await b.locator.locator(".params-expander").click();
  await b.expectParameterOptions("table name", [
    "records",
    "records_test",
    "records_train",
    "training",
    "",
  ]);
  await b.expectParameterOptions("vector column", ["index", "prediction", "x", "y", ""]);
  await b.expectParameterOptions("label column", ["index", "prediction", "x", "y", ""]);
});
