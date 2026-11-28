import { test, expect } from "../fixtures/frigate-test";

for (const [id, type, duration] of [
  ["R81", "camera_offline", 7200],
  ["R82", "camera_restored", 0],
  ["R83", "stream_frozen", 60],
  ["R84", "camera_obstructed", 15],
  ["R85", "camera_moved", 15],
  ["R89", "low_frame_rate", 30],
  ["R90", "recording_failure", 0],
  ["R95", "connection_instability", 0],
] as const) {
  test(`${id} saves and restores its camera health settings @mobile`, async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    let saved: Record<string, unknown> | undefined;
    await page.route("**/api/alert-rules", async (route) => {
      if (route.request().method() === "POST") {
        saved = { ...route.request().postDataJSON(), id };
        await route.fulfill({ status: 201, json: { id } });
      } else
        await route.fulfill({
          json: { rules: saved ? [saved] : [], history: [] },
        });
    });
    await page.route(`**/api/alert-rules/${id}`, async (route) => {
      saved = { ...route.request().postDataJSON(), id };
      await route.fulfill({ json: { id } });
    });
    await frigateApp.goto("/alert-rules");
    await page.getByLabel("Rule name").fill(`Health ${id}`);
    await page.getByLabel("Rule section").selectOption("health");
    const picker = page.getByLabel("Rule type");
    await picker.click();
    await page.getByRole("option", { name: new RegExp(`^${id}:`) }).click();
    const seconds = page.getByLabel("Condition duration (seconds)");
    const fps = page.getByLabel("Minimum capture rate (FPS)");
    const count = page.getByLabel("Number of disconnections");
    const window = page.getByLabel("Rolling window (seconds)");
    await expect(page.getByLabel("Monitoring zone")).toHaveCount(0);
    await expect(page.getByLabel("Object classification")).toHaveCount(0);
    await expect(page.getByRole("slider")).toHaveCount(0);
    await expect(page.getByLabel(/Repeat while/)).toHaveCount(duration ? 1 : 0);
    await expect(
      page.getByLabel("Enable rule", { exact: true }),
    ).not.toBeChecked();
    if (duration && id !== "R81") {
      await expect(seconds).toHaveValue(String(duration));
      await seconds.fill("17");
    } else await expect(seconds).toHaveCount(0);
    if (id === "R81") {
      await expect(page.getByLabel("Hours", { exact: true })).toHaveValue("2");
      await page.getByLabel("Minutes", { exact: true }).fill("13");
    }
    if (id === "R89") {
      await expect(fps).toHaveValue("2");
      await fps.fill("0");
      await page
        .getByRole("button", { name: "Validate without sending" })
        .click();
      await expect(page.getByRole("status")).toContainText("greater than 0");
      await fps.fill("1.5");
    } else await expect(fps).toHaveCount(0);
    if (id === "R95") {
      await expect(count).toHaveValue("3");
      await expect(window).toHaveValue("600");
      await count.fill("4");
      await window.fill("90");
    } else {
      await expect(count).toHaveCount(0);
      await expect(window).toHaveCount(0);
    }
    const save = page.getByRole("button", { name: "Save rule" });
    await save.click();
    await page.getByRole("button", { name: "Edit", exact: true }).click();
    await expect(picker).toHaveText(new RegExp(`^${id}:`));
    expect(saved).toMatchObject({
      rule_type: type,
      enabled: false,
      duration_seconds: id === "R81" ? 7980 : duration ? 17 : 0,
    });
    if (duration && id !== "R81") await expect(seconds).toHaveValue("17");
    if (id === "R89") await expect(fps).toHaveValue("1.5");
    if (id === "R95") {
      await expect(count).toHaveValue("4");
      await expect(window).toHaveValue("90");
    }
    if (id === "R89" || id === "R95") {
      await picker.click();
      await page.getByRole("option", { name: /^R82:/ }).click();
      await save.click();
      await expect.poll(() => saved?.rule_type).toBe("camera_restored");
      for (const key of ["minimum_fps", "disconnect_count", "window_seconds"])
        expect(saved).not.toHaveProperty(key);
    }
  });
}
