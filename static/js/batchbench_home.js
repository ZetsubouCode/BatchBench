(() => {
  document.addEventListener('DOMContentLoaded', () => {
    const q = id => document.getElementById(id);
    if (!q('bb-home-active')) return;
    const role = name => window.bbPathContext?.readRole(name) || '';
    const nameOf = path => path.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || path;
    let snapshot = null;
    let scanMayBeStale = false;
    const readOnlyTabs = new Set(['#tab-home','#tab-health','#tab-guide','#tab-tag-wiki','#tab-settings','#tab-clip-tokens','#tab-palette-helper']);
    let projectPath = role('project');
    let datasetPath = role('dataset');
    const number = value => Number.isInteger(value) && value >= 0 ? value.toLocaleString() : '—';

    function render() {
      const hub=window.bbProjectHub?.active();
      const project = hub?.root || role('project'), dataset = role('dataset');
      q('bb-home-active').hidden = !project;
      q('bb-home-empty').hidden = !!project;
      q('bb-home-project-name').textContent = hub?.name || (project ? nameOf(project) : 'Project');
      q('bb-home-project-name').title = project;
      q('bb-home-project-status').textContent = window.bbPathContext?.getProjectSnapshot()?.label || (hub?.type==='standalone'?'Standalone dataset':'Status not checked');
      const current = dataset && snapshot?.path === dataset ? snapshot : null;
      const report = current?.summary;
      const state = q('bb-home-health-state');
      const info = q('bb-home-health-detail');
      const time = q('bb-home-health-time');
      const ready = current?.state === 'ready';
      const attention = ready && current.errorGroups + current.warningGroups > 0;
      state.dataset.state = ready ? (attention ? 'issues' : 'clear') : current?.state || 'unknown';
      state.textContent = !dataset ? 'No dataset selected' : ready ? (attention ? 'Issues found' : 'No issues found')
        : current?.state === 'loading' ? 'Inspecting…' : current?.state === 'stale' ? 'Needs reinspection'
        : current?.state === 'error' ? 'Inspection failed' : 'Not inspected';
      info.textContent = !dataset ? 'Select a dataset folder to inspect its images and captions.'
        : ready ? (attention ? `${current.errorGroups} error groups · ${current.warningGroups} warning groups` : 'No issues found in the last inspection.')
        : current?.state === 'stale' ? 'Dataset may have changed. Inspect again for current results.'
        : current?.state === 'loading' ? 'Dataset Health is inspecting the selected folder.'
        : current?.state === 'error' ? 'Open Dataset Health to review the error and retry.'
        : 'Run an inspection to check image and caption integrity.';
      time.hidden = !current?.inspectedAt;
      time.textContent = current?.inspectedAt ? `Last inspected: ${new Date(current.inspectedAt).toLocaleString()} · ${current.recursive ? 'Recursive' : 'Top level'}` : '';
      const values = {images:report?.total_images,captions:report?.valid_pairs,missing:report?.missing_txt,issues:current?.otherGroups};
      for (const [key,value] of Object.entries(values)) {
        q('bb-home-'+key).textContent = number(value);
        const metric = document.querySelector(`[data-home-metric="${key}"]`);
        metric.dataset.attention = ready && ['missing','issues'].includes(key) && Number.isInteger(value) ? (value > 0 ? 'true' : 'clear') : '';
      }
      const total = values.images, paired = values.captions;
      const coverage = Number.isInteger(total) && total > 0 && Number.isInteger(paired) && paired >= 0 && paired <= total;
      q('bb-home-coverage').hidden = !coverage;
      if (coverage) {
        const percent = Math.round(paired / total * 1000) / 10;
        q('bb-home-coverage-value').textContent = percent.toLocaleString() + '%';
        q('bb-home-progress').setAttribute('aria-valuenow', String(percent));
        q('bb-home-progress-fill').style.width = percent + '%';
        q('bb-home-coverage-detail').textContent = `${number(paired)} of ${number(total)} images have captions · presence only, not tagging completion`;
      }
      const inspect = q('bb-home-inspect');
      inspect.disabled = current?.state === 'loading';
      inspect.innerHTML = '<i class="bi bi-search" aria-hidden="true"></i> ' + (ready ? 'View inspection' : current?.state === 'stale' ? 'Inspect again' : current?.state === 'loading' ? 'Inspecting…' : 'Inspect dataset');
    }

    document.addEventListener('bb:project-snapshot', render);
    document.addEventListener('bb:hub-refresh',render);
    document.addEventListener('bb:hub-health-recorded',event=>{if(!snapshot&&event.detail.path===role('dataset')){snapshot=event.detail;render();}});
    document.addEventListener('bb:path-context', () => {
      const project = role('project'), dataset = role('dataset');
      if (project !== projectPath || dataset !== datasetPath) {
        snapshot = null;
        scanMayBeStale = false;
        q('bb-home-folder-status').textContent = '';
        projectPath = project; datasetPath = dataset;
      }
      render();
    });
    document.addEventListener('bb:health-snapshot', event => {
      const next = event.detail;
      if (!next.path || next.path !== role('dataset')) return;
      if (next.state === 'stale') {
        if (snapshot?.path === next.path) snapshot = {...snapshot,state:'stale'};
      } else if (next.state === 'loading' || next.state === 'error') {
        if (next.state === 'loading') scanMayBeStale = false;
        snapshot = snapshot?.path === next.path ? {...snapshot,...next} : next;
      } else { snapshot = scanMayBeStale ? {...next,state:'stale'} : next; }
      render();
    });
    // Reports are session-only. Visiting a tool that can write files makes
    // the previous result potentially stale; never claim current readiness.
    document.querySelector('.bb-tool-menu')?.addEventListener('shown.bs.tab', event => {
      const target = event.target.dataset.bsTarget;
      if (!readOnlyTabs.has(target) && snapshot) {
        if (snapshot.state === 'loading') scanMayBeStale = true;
        if (snapshot.state === 'ready') {
          snapshot = {...snapshot,state:'stale'};
          render();
        }
      }
    });
    q('bb-home-inspect').addEventListener('click', () => {
      const dataset = role('dataset');
      const tab = q('bb-tool-health');
      if (!tab) return;
      if (dataset && snapshot?.path === dataset && snapshot.state === 'ready' &&
          q('health-dataset').value.trim() === dataset) { tab.click(); return; }
      tab.click();
      if (!dataset) { q('health-dataset')?.focus(); return; }
      const input = q('health-dataset');
      if (!input || !q('health-scan') || !tab.classList.contains('active')) return;
      if (input.value !== dataset) input.value = dataset;
      q('health-scan').click();
    });
    q('bb-home-open-folder').addEventListener('click', async () => {
      const path = window.bbProjectHub?.active()?.root || role('project');
      if (!path) return;
      const button = q('bb-home-open-folder'), feedback = q('bb-home-folder-status');
      button.disabled = true; feedback.textContent = 'Opening project folder…';
      try {
        const response = await fetch('/api/pipeline/open-path',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})});
        const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.error || 'Could not open project folder.');
        feedback.textContent = 'Project folder opened.';
      } catch (error) { feedback.textContent = error.message; }
      finally { button.disabled = false; }
    });
    q('bb-home-browse-tools').addEventListener('click', () => {
      const toggle = q('bb-rail-toggle'), search = q('bb-tool-search');
      if (!toggle || !search) return;
      if (toggle.getAttribute('aria-expanded') === 'false') toggle.click();
      search.focus();
    });
    render();
  });
})();
