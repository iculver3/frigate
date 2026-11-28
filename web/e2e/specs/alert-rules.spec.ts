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
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  const picker = page.getByRole("combobox", { name: "Rule type" });
  await picker.click();
  await page.getByRole("option", { name: "R02: Motion detected" }).click();
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect.poll(() => rules[0].rule_type).toBe("motion");
  expect(rules[0].duration_seconds).toBe(0);
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await expect(picker).toHaveText("R02: Motion detected");
});

test("rule type catalog groups all rules and skips unavailable options @mobile", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  await page.route("**/api/alert-rules", (route) =>
    route.fulfill({ json: { rules: [], history: [] } }),
  );
  await frigateApp.goto("/alert-rules");
  const picker = page.getByRole("combobox", { name: "Rule type" });
  await picker.click();
  const list = page.getByRole("listbox");
  await expect(list.getByRole("group")).toHaveCount(9);
  const sections = [
    ["Motion and inactivity rules", 1, 7],
    ["Zone and area monitoring rules", 8, 21],
    ["Object detection rules", 22, 34],
    ["Behavioral and safety monitoring rules", 35, 48],
    ["Vehicle and parking rules", 49, 60],
    ["Environmental detection rules", 61, 70],
    ["Audio detection rules", 71, 80],
    ["Camera health and system monitoring rules", 81, 95],
    ["Compound notification rules", 96, 107],
  ] as const;
  for (const [name, first, last] of sections) {
    await expect(
      list.getByRole("group", { name }).getByRole("option"),
    ).toHaveText(
      Array.from(
        { length: last - first + 1 },
        (_, i) => new RegExp(`^R${String(first + i).padStart(2, "0")}: [A-Z]`),
      ),
    );
  }
  await expect(list.getByRole("option", { disabled: false })).toHaveText([
    "R01: No motion detected",
    "R02: Motion detected",
    "R09: Area entered",
    "R10: Area exited",
    "R22: Specified object detected",
    "R81: Camera offline",
  ]);
  await expect(list.getByRole("option", { disabled: true })).toHaveCount(101);
  const motion = list.getByRole("option", { name: "R02: Motion detected" });
  await expect(motion).toHaveCSS("font-weight", "700");
  const last = list.getByRole("option", { name: "R107: Escalating event" });
  await last.scrollIntoViewIfNeeded();
  await expect(last).toBeInViewport();
  await expect(last).toBeDisabled();
  await expect(last).toHaveCSS("opacity", "0.5");

  await motion.focus();
  await page.keyboard.press("ArrowDown");
  await expect(
    list.getByRole("option", { name: "R09: Area entered" }),
  ).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(picker).toHaveText("R09: Area entered");
});
