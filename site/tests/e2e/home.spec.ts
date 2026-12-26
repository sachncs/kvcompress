import { expect, test } from '@playwright/test';

test('desktop navigation and FAQ are accessible', async ({ page }) => {
  await page.goto('/');
  await expect(page).toHaveTitle(/kvfold/i);
  await expect(page.getByRole('link', { name: /kvfold home/i })).toBeVisible();
  await expect(page.getByRole('link', { name: /kvfold on github/i })).toBeVisible();

  const question = page.locator('#faq summary', { hasText: /should i use jolt or a quantiser/i });
  const answer = question.locator('xpath=..');
  await expect(answer).not.toHaveAttribute('open', '');
  await question.click();
  await expect(answer).toHaveAttribute('open', '');
});

test('mobile navigation opens and closes', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const menu = page.getByRole('button', { name: /open navigation menu/i });
  await menu.click();
  await expect(page.getByRole('button', { name: /close navigation menu/i })).toBeVisible();
  await page.getByRole('navigation', { name: 'Mobile' }).getByRole('link', { name: 'Methods' }).click();
  await expect(page.getByRole('button', { name: /open navigation menu/i })).toBeVisible();
});

test('theme toggle updates the document theme', async ({ page }) => {
  await page.goto('/');
  const toggle = page.getByRole('button', { name: /switch to (light|dark) theme/i });
  const before = await page.locator('html').getAttribute('class');
  await toggle.click();
  await expect.poll(() => page.locator('html').getAttribute('class')).not.toBe(before);
});

test('documentation stays on the product site', async ({ page }) => {
  await page.goto('/');
  const docs = page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Docs' });
  await expect(docs).not.toHaveAttribute('target', '_blank');
  await expect(docs).toHaveAttribute('href', /page=docs/);
});

test('results switch model and offer a table view of the chart', async ({ page }) => {
  await page.goto('/');
  const results = page.locator('#results');
  await expect(results.getByRole('img', { name: /GPT-2 small/ })).toBeVisible();
  await results.getByRole('radio', { name: 'TinyLlama 1.1B' }).click();
  await expect(results.getByRole('radio', { name: 'TinyLlama 1.1B' })).toHaveAttribute('aria-checked', 'true');
  await expect(results.getByRole('img', { name: /TinyLlama 1\.1B/ })).toBeVisible();
  await results.getByRole('button', { name: 'Show as table' }).click();
  await expect(results.getByRole('cell', { name: 'jolt=int2' })).toBeVisible();
  await expect(results.getByRole('table', { name: /perplexity/i })).toBeVisible();
});

test('standalone documentation and onboarding pages render', async ({ page }) => {
  await page.goto('?page=docs');
  await expect(page.getByRole('heading', { name: /compress the cache/i })).toBeVisible();
  await page.goto('?page=onboarding');
  await expect(page.getByRole('heading', { name: /clean path from clone/i })).toBeVisible();
  await page.goto('?page=examples');
  await expect(page.getByRole('heading', { name: /start with a pattern/i })).toBeVisible();
});

test('reduced motion renders content without an entrance fade', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  await expect(page.locator('h1')).toHaveCSS('opacity', '1');
});
