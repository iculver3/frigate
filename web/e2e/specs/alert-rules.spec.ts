import { test, expect } from "../fixtures/frigate-test";

test("admin creates and activates a timed alert rule", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  let rules: Record<string, unknown>[] = [];
  await page.route("**/api/alert-rules", async (route) => {
    if (route.request().method() === "POST") {
      rules = [{ ...route.request().postDataJSON(), id: "sample" }];
      await route.fulfill({ status: 201, json: { id: "sample" } });
    } else await route.fulfill({ json: { rules, history: [] } });
  });
  await page.route("**/api/alert-rules/sample", async (route) => {
    rules = [{ ...route.request().postDataJSON(), id: "sample" }];
    await route.fulfill({ json: { id: "sample" } });
  });
  if (frigateApp.isMobile) await frigateApp.goto("/alert-rules");
  else {
    await frigateApp.goto("/");
    await page.locator('aside a[href="/alert-rules"]').click();
  }
  await page.getByLabel("Rule name").fill("Quiet yard");
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect(page.getByText("Quiet yard", { exact: true })).toBeVisible();
  expect(rules[0]).toMatchObject({
    rule_type: "no_motion",
    duration_seconds: 7200,
    enabled: false,
  });
  await page.getByRole("button", { name: "Activate", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Pause", exact: true }),
  ).toBeVisible();
  expect(rules[0].enabled).toBe(true);
});
