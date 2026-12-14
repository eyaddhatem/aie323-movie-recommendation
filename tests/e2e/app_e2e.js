// End-to-end browser test of the Streamlit app (28 checks). Start the app first: streamlit run app/app.py --server.headless true
// then: npm i playwright (or use a preinstalled one) and run: node tests/e2e/app_e2e.js docs/test_evidence
const { chromium } = require('playwright');
const out = process.argv[2];
const results = [];
function ok(name, cond, info = '') { results.push({ name, pass: !!cond, info }); console.log((cond ? 'PASS ' : 'FAIL ') + name + (info ? ' | ' + info : '')); }

(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1400, height: 1000 } });
  const errors = [];
  p.on('pageerror', e => errors.push(String(e)));
  await p.goto('http://127.0.0.1:8501/', { waitUntil: 'domcontentloaded' });
  await p.getByText('Movie Recommendation & Audience Mining').first().waitFor({ timeout: 120000 });
  const idle = async () => { await p.waitForTimeout(600); for (let i = 0; i < 120; i++) { if (!(await p.locator('[data-testid="stStatusWidget"]').isVisible().catch(() => false))) break; await p.waitForTimeout(500); } await p.waitForTimeout(400); };
  await idle();
  const exc = async () => (await p.locator('[data-testid="stException"]').count());

  // T1 cold start
  ok('T1 cold start shows popularity fallback', await p.getByText('Popularity (not enough ratings: cold start)').isVisible());
  await p.screenshot({ path: out + '/01_cold_start.png' });

  // T2 search + add rating
  await p.getByPlaceholder('e.g. Matrix, Toy Story, Godfather').fill('Matrix'); await p.keyboard.press('Enter'); await idle();
  ok('T2a search finds movies', await p.getByText('Pick the movie').isVisible());
  await p.getByRole('button', { name: 'Add rating' }).click(); await idle();
  ok('T2b rating added to sidebar', await p.getByText('1 rated').isVisible());
  // invalid search
  await p.getByPlaceholder('e.g. Matrix, Toy Story, Godfather').fill('zzqqxxnotamovie'); await p.keyboard.press('Enter'); await idle();
  ok('T2c unknown title handled gracefully', await p.getByText('No movie found with that text').isVisible());
  await p.getByPlaceholder('e.g. Matrix, Toy Story, Godfather').fill(''); await p.keyboard.press('Enter'); await idle();

  // T3 persona
  await p.getByRole('button', { name: 'Sci-fi fan' }).click(); await idle();
  ok('T3 persona loads 5 ratings', await p.getByText('5 rated').isVisible());
  for (const model of ['UserCF', 'ItemCF', 'Content (genre)', 'Popularity']) {
    const sel = p.locator('[data-testid="stSelectbox"]').filter({ hasText: 'Model' }).first();
    await sel.click(); await p.getByRole('option', { name: model, exact: true }).click(); await idle();
    const used = await p.getByText('Model used:').first().innerText();
    const rows = await p.locator('[data-testid="stDataFrame"]').first().count();
    ok(`T4 recommend with ${model}`, used.includes(model) && rows > 0 && (await exc()) === 0, used);
    if (model === 'UserCF') await p.screenshot({ path: out + '/02_recommend_usercf.png', fullPage: true });
  }
  ok('T5 audience-group matching shown', await p.getByText('Closest group').isVisible(), (await p.getByText('Closest group').innerText()).slice(0, 120));

  // T6 genre filter
  const ms = p.locator('[data-testid="stMultiSelect"]').first();
  await ms.locator('input').fill('Horror'); await p.keyboard.press('Enter'); await p.keyboard.press('Escape'); await idle();
  const g1 = await p.locator('[data-testid="stDataFrame"]').first().innerText().catch(()=> '');
  ok('T6 genre filter runs', (await exc()) === 0 && (await ms.innerText()).includes('Horror'));

  // T7 What-If
  await p.getByRole('tab', { name: 'What-If simulator' }).click(); await idle();
  const ov1 = await p.locator('[data-testid="stMetricValue"]').first().innerText();
  ok('T7a What-If baseline overlap 100% with no change', ov1.trim() === '100%', ov1);
  await p.locator('[data-testid="stTextInput"]').filter({ hasText: 'Add a hypothetical' }).locator('input').fill('Toy Story'); await p.keyboard.press('Enter'); await idle();
  const ov2 = await p.locator('[data-testid="stMetricValue"]').first().innerText();
  ok('T7b adding Toy Story changes the list', ov2.trim() !== '100%', ov2);
  ok('T7c comparison summary shown', await p.getByText('Summary:').isVisible(), await p.getByText('Summary:').innerText());
  await p.screenshot({ path: out + '/03_whatif.png', fullPage: true });

  // T8 Assistant
  await p.getByRole('tab', { name: 'Data-mining assistant' }).click(); await idle();
  const qs = [['Which model has the best NDCG@10 and what is it?', '0.195'],
              ['Which genre has the highest average rating?', 'Film-Noir'],
              ['What is the RMSE of ItemCF?', '0.866'],
              ['How many movies have fewer than 5 ratings?', '6,074'],
              ['Recommend movies for me', null],
              ['ما هو أفضل فيلم تقييما؟', 'Shawshank'],
              ['How many ratings does Toy Story have?', '215 ratings'],
              ['Which cluster likes horror?', 'cluster 2'],
              ['What is the RMSE of a deep neural network?', 'did not train'],
              ['What is the weather in Cairo?', 'I can only answer']];
  for (const [q, expect] of qs) {
    const prev = await p.locator('[data-testid="stChatMessage"]').last().innerText();
    await p.getByPlaceholder('Type your question (English or Arabic)...').fill(q); await p.keyboard.press('Enter');
    // wait for the new reply: reading right after Enter can still see the previous answer
    await p.waitForFunction(prev => { const m = document.querySelectorAll('[data-testid="stChatMessage"]'); return m.length && m[m.length - 1].innerText !== prev; }, prev, { timeout: 60000 }).catch(() => {});
    await idle();
    const last = await p.locator('[data-testid="stChatMessage"]').last().innerText();
    ok(`T8 assistant: ${q}`, expect ? last.includes(expect) : last.length > 20, last.replace(/\s+/g, ' ').slice(0, 160));
  }
  await p.screenshot({ path: out + '/04_assistant.png', fullPage: true });

  // T9 models tab, about
  await p.getByRole('tab', { name: 'Models & insights' }).click(); await idle();
  ok('T9 models table and figure shown', (await p.locator('[data-testid="stImage"], [data-testid="stFullScreenFrame"] img').count()) > 0 && (await exc()) === 0);
  await p.getByRole('tab', { name: 'About' }).click(); await idle();
  ok('T10 about tab', await p.getByText('What this is.').isVisible());
  ok('T11 no Python exceptions on page', (await exc()) === 0);
  ok('T12 no browser JS errors', errors.length === 0, errors.join(';').slice(0, 200));
  require('fs').writeFileSync(out + '/e2e_results.json', JSON.stringify(results, null, 1));
  await b.close();
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(1); });
