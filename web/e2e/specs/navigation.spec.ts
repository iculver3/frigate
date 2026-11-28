/**
 * Navigation tests -- CRITICAL tier.
 *
 * Covers sidebar (desktop) / bottombar (mobile) link set, conditional
 * nav items (faces, chat, classification), settings menu navigation,
 * unknown-route redirect to /, and mobile-specific nav behaviors.
 */

import { test, expect } from "../fixtures/frigate-test";
import { BasePage } from "../pages/base.page";

const SHARED_ROUTES = ["/review", "/explore"] as const;

test.describe("Navigation — primary links @critical", () => {
  test("every primary link is visible and navigates", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const routes = frigateApp.isMobile
      ? SHARED_ROUTES
      : [...SHARED_ROUTES, "/export"];
    for (const route of routes) {
      await expect(
        frigateApp.page.locator(`a[href="${route}"]`).first(),
      ).toBeVisible();
    }
    const base = new BasePage(frigateApp.page, !frigateApp.isMobile);
    for (const route of routes) {
      await base.navigateTo(route);
      await expect(frigateApp.page).toHaveURL(new RegExp(route));
      await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
    }
  });

  test("desktop sidebar has one link back to Live", async ({ frigateApp }) => {
    test.skip(frigateApp.isMobile, "Desktop sidebar");
    await frigateApp.goto("/review");
    const liveLink = frigateApp.page.locator('aside a[href="/"]');
    await expect(liveLink).toHaveCount(1);
    await liveLink.click();
    await expect(frigateApp.page).toHaveURL(/\/$/);
  });

  test("unknown route redirects to /", async ({ frigateApp }) => {
    await frigateApp.page.goto("/nonexistent-route");
    await frigateApp.page.waitForSelector("#pageRoot", { timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/\/$/);
    await expect(
      frigateApp.page.locator("[data-camera='front_door']"),
    ).toBeVisible({ timeout: 10_000 });
  });
});

test.describe("Navigation — conditional items @critical", () => {
  test("/faces is hidden when face_recognition.enabled is false", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    await expect(
      frigateApp.page.locator('a[href="/faces"]').first(),
    ).toHaveCount(0);
  });

  test("/faces is visible when face_recognition.enabled is true (desktop)", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Desktop sidebar");
    await frigateApp.installDefaults({
      config: { face_recognition: { enabled: true } },
    });
    await frigateApp.goto("/");
    await expect(
      frigateApp.page.locator('a[href="/faces"]').first(),
    ).toBeVisible();
  });

  test("/chat is hidden when no agent has the chat role", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        genai: {
          descriptions_only: {
            provider: "ollama",
            model: "llava",
            roles: ["descriptions"],
          },
        },
      },
    });
    await frigateApp.goto("/");
    await expect(
      frigateApp.page.locator('a[href="/chat"]').first(),
    ).toHaveCount(0);
  });

  test("/chat opens when an agent has the chat role", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        genai: {
          chat_agent: {
            provider: "ollama",
            model: "llava",
            roles: ["chat"],
          },
        },
      },
    });
    await frigateApp.goto("/");
    const base = new BasePage(frigateApp.page, !frigateApp.isMobile);
    const nav = frigateApp.isMobile ? base.bottombar : base.sidebar;
    await expect(nav.locator('a[href="/export"]')).toHaveCount(
      frigateApp.isMobile ? 0 : 1,
    );
    await nav.locator('a[href="/chat"]').click();
    await expect(frigateApp.page).toHaveURL("/chat");
    await expect(frigateApp.page.getByPlaceholder(/ask/i)).toBeVisible();
  });

  test("/classification is visible for admin on desktop", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Desktop sidebar");
    await frigateApp.goto("/");
    await expect(
      frigateApp.page.locator('a[href="/classification"]').first(),
    ).toBeVisible();
  });
});

test.describe("Navigation — settings menu (desktop) @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Sidebar settings menu is desktop-only",
  );

  test("shows CameraAI install metadata and Documentation without a GitHub menu choice", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/");
    await expect(page).toHaveTitle("Live - CameraAI");
    const manifestUrl = await page
      .locator('link[rel="manifest"]')
      .getAttribute("href");
    expect(manifestUrl).toBeTruthy();
    const manifest = await page.request.get(manifestUrl!);
    expect(await manifest.json()).toMatchObject({
      name: "CameraAI",
      short_name: "CameraAI",
    });
    await page
      .locator("aside .mb-8 div[class*='cursor-pointer']")
      .first()
      .click();
    const menu = page.getByRole("menu");
    await expect(
      menu.getByText("Documentation", { exact: true }),
    ).toBeVisible();
    await expect(
      menu.getByRole("link", { name: /documentation/i }),
    ).toHaveAttribute("href", new URL("/docs/", page.url()).href);
    await expect(menu.getByText(/GitHub/i)).toHaveCount(0);
  });

  const TARGETS = [
    { label: "Settings", url: /\/settings/ },
    { label: "Health and Metrics", url: /\/system/ },
    { label: "Logs", url: /\/logs/ },
    { label: "Configuration Editor", url: /\/config/ },
  ];

  for (const target of TARGETS) {
    test(`menu → ${target.label} navigates`, async ({ frigateApp }) => {
      await frigateApp.goto("/");
      const gear = frigateApp.page
        .locator("aside .mb-8 div[class*='cursor-pointer']")
        .first();
      await gear.click();
      await frigateApp.page.getByLabel(target.label, { exact: true }).click();
      await expect(frigateApp.page).toHaveURL(target.url);
    });
  }
});

test.describe("Navigation — mobile @critical @mobile", () => {
  test("mobile bottombar visible, sidebar not rendered", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    await expect(frigateApp.page.locator("aside")).toHaveCount(0);
    for (const route of SHARED_ROUTES) {
      await expect(
        frigateApp.page.locator(`a[href="${route}"]`).first(),
      ).toBeVisible();
    }
  });

  test("mobile nav survives route change", async ({ frigateApp }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    const reviewLink = frigateApp.page.locator('a[href="/review"]').first();
    await reviewLink.click();
    await expect(frigateApp.page).toHaveURL(/\/review/);
    await expect(
      frigateApp.page.locator('a[href="/review"]').first(),
    ).toBeVisible();
  });
});
