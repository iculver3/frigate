import { test, expect } from "../fixtures/frigate-test";
import config from "../fixtures/mock-data/config-snapshot.json" with { type: "json" };

test("zone rules restore permitted hours on edit and clear them on type change @mobile", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  const camera = config.cameras.front_door;
  await page.route("**/api/config", (route) =>
    route.fulfill({
      json: {
        ...config,
        ui: { ...config.ui, timezone: "America/Denver" },
        cameras: {
          front_door: { ...camera, zones: { yard: { enabled: true } } },
        },
      },
    }),
  );
  let saved: Record<string, unknown>[] = [];
  await page.route("**/api/alert-rules", async (route) => {
    if (route.request().method() === "POST") {
      saved = [
        ...saved,
        { ...route.request().postDataJSON(), id: String(saved.length) },
      ];
      await route.fulfill({ status: 201, json: {} });
    } else await route.fulfill({ json: { rules: saved, history: [] } });
  });
  await frigateApp.goto("/alert-rules");
  await page.getByLabel("Rule name").fill("Yard");
  await page.getByLabel("Rule section").selectOption("zone");
  const choose = async (name: RegExp) => {
    await page.getByLabel("Rule type").click();
    await page.getByRole("option", { name }).click();
  };
  await choose(/^R11:/);
  await expect(page.getByLabel("Monitoring zone")).toHaveValue("yard");
  await expect(page.getByLabel("Object classification")).toBeEnabled();
  await expect(page.getByRole("slider")).toBeDisabled();
  await choose(/^R16:/);
  await expect(page.getByLabel(/Time zone/)).toHaveValue("America/Denver");
  await page.getByLabel("Permitted from").fill("22:00");
  await page.getByLabel("Permitted until").fill("06:00");
  await page.getByRole("button", { name: "Save rule" }).click();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  expect(saved[0]).toMatchObject({
    rule_type: "zone_after_hours",
    enabled: false,
    zone: "yard",
    permitted_hours: {
      start: "22:00",
      end: "06:00",
      timezone: "America/Denver",
    },
  });
  await expect(page.getByLabel("Permitted from")).toHaveValue("22:00");
  await page.getByRole("button", { name: "Clone", exact: true }).click();
  await expect(page.getByLabel("Permitted until")).toHaveValue("06:00");
  await choose(/^R12:/);
  await expect(page.getByLabel("Permitted until")).toHaveCount(0);
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect.poll(() => saved.length).toBe(2);
  expect(saved[1]).toMatchObject({
    rule_type: "zone_vacant",
    enabled: false,
    minimum_confidence: 0,
  });
  expect(saved[1]).not.toHaveProperty("permitted_hours");
});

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
  const section = page.getByRole("combobox", { name: "Rule section" });
  const picker = page.getByRole("combobox", { name: "Rule type" });
  await section.selectOption("environment");
  await expect(page.getByRole("button", { name: "Save rule" })).toBeDisabled();
  await picker.click();
  await page
    .getByRole("option", { name: "R62: Possible fire detected" })
    .click();
  await expect(page.getByLabel("Object classification")).toHaveCount(0);
  await expect(page.getByRole("slider")).toBeEnabled();
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect.poll(() => rules[0].rule_type).toBe("fire_detected");
  expect(rules[0].duration_seconds).toBe(0);
  expect(rules[0].minimum_confidence).toBe(0.8);
  await expect(section).toHaveValue("motion");
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await expect(section).toHaveValue("environment");
  await expect(picker).toHaveText("R62: Possible fire detected");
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
  const section = page.getByRole("combobox", { name: "Rule section" });
  const list = page.getByRole("listbox");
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
  await expect(section.locator("option")).toHaveText(
    sections.map(([name]) => name),
  );
  const enabled = [];
  for (const [name, first, last] of sections) {
    await section.selectOption({ label: name });
    if (first !== 1) {
      await expect(
        page.getByRole("button", { name: "Save rule" }),
      ).toBeDisabled();
      await expect(
        page.getByRole("button", { name: "Validate without sending" }),
      ).toBeDisabled();
    }
    await picker.click();
    await expect(list.getByRole("option")).toHaveText(
      Array.from(
        { length: last - first + 1 },
        (_, i) => new RegExp(`^R${String(first + i).padStart(2, "0")}: [A-Z]`),
      ),
    );
    enabled.push(
      ...(await list
        .getByRole("option", { disabled: false })
        .allTextContents()),
    );
    await page.keyboard.press("Escape");
  }
  expect(enabled).toEqual([
    "R01: No motion detected",
    "R02: Motion detected",
    "R09: Area entered",
    "R10: Area exited",
    "R11: Area occupied",
    "R12: Area vacant",
    "R16: Unauthorized time-of-day entry",
    "R22: Specified object detected",
    "R37: Possible fall detected",
    "R61: Possible smoke detected",
    "R62: Possible fire detected",
    "R71: Loud noise detected",
    "R72: Extended loud noise",
    "R74: Possible glass breaking",
    "R75: Possible gunshot detected",
    "R77: Alarm detected",
    "R81: Camera offline",
    "R82: Camera restored",
    "R83: Video stream frozen",
    "R84: Possible camera obstruction",
    "R85: Camera moved",
    "R89: Low frame rate",
    "R90: Recording failure",
    "R95: Camera connection instability",
    "R101: Extended inactivity",
  ]);
  await section.selectOption("vehicle");
  await expect(picker).toHaveText("No implemented rules in this section");
  await section.selectOption("zone");
  await picker.click();
  const unavailable = list.getByRole("option", {
    name: "R08: Area not entered",
  });
  await expect(unavailable).toBeDisabled();
  await expect(unavailable).toHaveCSS("opacity", "0.5");
  const enter = list.getByRole("option", { name: "R09: Area entered" });
  await expect(enter).toHaveCSS("font-weight", "700");
  await enter.focus();
  await page.keyboard.press("ArrowDown");
  await expect(
    list.getByRole("option", { name: "R10: Area exited" }),
  ).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(picker).toHaveText("R10: Area exited");
});

test("R37 saves a draft and explains why activation is unavailable @mobile", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  let rules: Record<string, unknown>[] = [];
  await page.route("**/api/alert-rules", async (route) => {
    if (route.request().method() === "POST") {
      rules = [{ ...route.request().postDataJSON(), id: "r37" }];
      await route.fulfill({ status: 201, json: { id: "r37" } });
    } else await route.fulfill({ json: { rules, history: [] } });
  });
  await page.route("**/api/alert-rules/r37", (route) =>
    route.fulfill({ status: 422, json: { detail: "live_fall_unavailable" } }),
  );
  await frigateApp.goto("/alert-rules");
  await page.getByLabel("Rule name").fill("Check for a fall");
  await page.getByLabel("Rule section").selectOption("behavior");
  await page.getByLabel("Rule type").click();
  await page
    .getByRole("option", { name: "R37: Possible fall detected" })
    .click();
  await expect(page.getByText(/This experimental classifier/)).toBeVisible();
  await expect(page.getByRole("slider")).toBeDisabled();
  await expect(page.getByLabel("Monitoring zone")).toBeDisabled();
  await page.getByRole("button", { name: "Save rule" }).click();
  await page.getByRole("button", { name: "Activate", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("fixed camera");
  expect(rules[0]).toMatchObject({
    rule_type: "possible_fall",
    duration_seconds: 0,
    minimum_confidence: 0,
    enabled: false,
  });
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await expect(page.getByLabel("Rule section")).toHaveValue("behavior");
  await expect(page.getByLabel("Rule type")).toHaveText(
    "R37: Possible fall detected",
  );
});

test("R101 saves a four-hour rule and restores its settings for editing @mobile", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  let rules: Record<string, unknown>[] = [];
  await page.route("**/api/alert-rules", async (route) => {
    if (route.request().method() === "POST") {
      rules = [{ ...route.request().postDataJSON(), id: "r101" }];
      await route.fulfill({ status: 201, json: { id: "r101" } });
    } else await route.fulfill({ json: { rules, history: [] } });
  });
  await page.route("**/api/alert-rules/r101", async (route) => {
    rules = [{ ...route.request().postDataJSON(), id: "r101" }];
    await route.fulfill({ json: { id: "r101" } });
  });
  await frigateApp.goto("/alert-rules");
  await page.getByLabel("Rule name").fill("Empty workshop");
  await page.getByLabel("Rule section").selectOption("compound");
  const picker = page.getByLabel("Rule type");
  await picker.click();
  await page.getByRole("option", { name: "R101: Extended inactivity" }).click();
  await expect(page.getByText(/neither motion nor a person/)).toBeVisible();
  await expect(page.getByLabel("Hours", { exact: true })).toHaveValue("4");
  await expect(page.getByRole("slider")).toBeDisabled();
  await expect(page.getByLabel("Monitoring zone")).toBeDisabled();
  await expect(page.getByLabel("Object classification")).toHaveCount(0);
  await page.getByRole("button", { name: "Save rule" }).click();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  expect(rules[0]).toMatchObject({
    rule_type: "extended_inactivity",
    duration_seconds: 14400,
    enabled: false,
  });
  await expect(page.getByLabel("Rule section")).toHaveValue("compound");
  await expect(picker).toHaveText("R101: Extended inactivity");
  await page.getByLabel("Minutes", { exact: true }).fill("15");
  await page.getByLabel("Enable rule", { exact: true }).check();
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect.poll(() => rules[0].enabled).toBe(true);
  expect(rules[0].duration_seconds).toBe(15300);
});

test("audio rules save editable loudness thresholds and reuse classifier settings @mobile", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  let rules: Record<string, unknown>[] = [];
  await page.route("**/api/alert-rules", async (route) => {
    if (route.request().method() === "POST") {
      rules = [{ ...route.request().postDataJSON(), id: "audio" }];
      await route.fulfill({ status: 201, json: { id: "audio" } });
    } else await route.fulfill({ json: { rules, history: [] } });
  });
  await page.route("**/api/alert-rules/audio", async (route) => {
    rules = [{ ...route.request().postDataJSON(), id: "audio" }];
    await route.fulfill({ json: { id: "audio" } });
  });
  await frigateApp.goto("/alert-rules");
  await page.getByLabel("Rule name").fill("Workshop sound");
  await page.getByLabel("Rule section").selectOption("audio");
  const choose = async (name: string) => {
    await page.getByLabel("Rule type").click();
    await page.getByRole("option", { name, exact: true }).click();
  };
  const rms = page.getByRole("spinbutton", { name: /Volume threshold/ });
  const duration = page.getByLabel("Continuous loudness duration (seconds)");
  await choose("R71: Loud noise detected");
  await expect(rms).toHaveValue("1000");
  await expect(duration).toHaveCount(0);
  await choose("R72: Extended loud noise");
  await expect(page.getByRole("slider")).toBeDisabled();
  await rms.fill("1200");
  await duration.fill("12");
  await page.getByRole("button", { name: "Save rule" }).click();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await expect(rms).toHaveValue("1200");
  await expect(duration).toHaveValue("12");
  expect(rules[0]).toMatchObject({
    rule_type: "extended_loud_noise",
    duration_seconds: 12,
    audio_threshold_rms: 1200,
  });
  for (const [name, label] of [
    ["R74: Possible glass breaking", "shatter"],
    ["R75: Possible gunshot detected", "gunshot"],
    ["R77: Alarm detected", "siren"],
  ]) {
    await choose(name);
    await expect(
      page.getByText(new RegExp(`Listens for .*${label}`)),
    ).toBeVisible();
    await expect(page.getByRole("slider")).toBeEnabled();
    await expect(rms).toHaveCount(0);
  }
  await page.getByRole("button", { name: "Save rule" }).click();
  await expect.poll(() => rules[0].rule_type).toBe("alarm_detected");
  expect(rules[0]).toMatchObject({
    duration_seconds: 0,
    minimum_confidence: 0.8,
    enabled: false,
  });
  expect(rules[0]).not.toHaveProperty("audio_threshold_rms");
});
