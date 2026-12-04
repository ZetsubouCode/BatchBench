(() => {
  const roles = new Set(['project', 'dataset', 'source', 'output', 'working']);
  const key = role => `bb-path-${role}`;
  const recentKey = role => `bb-path-recent-${role}`;
  const read = name => { try { return localStorage.getItem(name) || ''; } catch (_) { return ''; } };
  const write = (name, value) => { try { localStorage.setItem(name, value); } catch (_) {} };
  const recent = role => { try { return JSON.parse(read(recentKey(role))) || []; } catch (_) { return []; } };
  const roleName = role => ({project:'Project root', dataset:'Dataset folder', source:'Source folder', output:'Output folder', working:'Working folder'})[role] || 'Folder';

  let projectSnapshot = null;

  function renderRailProject() {
    const project = read(key('project'));
    const name = document.getElementById('bb-rail-project');
    const count = document.getElementById('bb-rail-project-count');
    const status = document.getElementById('bb-rail-project-status');
    if (!name || !count || !status) return;
    const trimmed = project.replace(/[\\/]+$/, '');
    name.textContent = (trimmed.split(/[\\/]/).pop() || project) || 'No project selected';
    const hub = window.bbProjectHub?.active();
    if(hub) name.textContent = hub.name;
    name.title = hub?.root || project;
    // Only show live editor data for the exact selected project. Never persist
    // stale counts/readiness or scan a dataset merely to populate navigation.
    const snapshot = project && projectSnapshot?.root === project ? projectSnapshot : null;
    const known = snapshot && snapshot.ready && Number.isFinite(snapshot.total);
    count.hidden = !known;
    count.textContent = known ? `${snapshot.total} images · ${snapshot.staged || 0} staged` : '';
    status.hidden = !project && !hub;
    status.dataset.state = snapshot?.state || 'unknown';
    status.textContent = project || hub ? (snapshot?.label || (hub?.type==='standalone'?'Standalone dataset':'Status not checked')) : '';
    status.title = snapshot?.hint || '';
    document.dispatchEvent(new CustomEvent('bb:project-snapshot', {detail:{project, snapshot}}));
  }

  function setProjectSnapshot(snapshot) {
    projectSnapshot = snapshot;
    renderRailProject();
  }

  function renderContext() {
    renderRailProject();
    for (const role of ['project', 'dataset']) {
      const node = document.getElementById(`bb-context-${role}`);
      if (!node) continue;
      const value = read(key(role));
      const parts = value.replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean);
      node.textContent = value ? (parts.length > 3 ? '… / ' + parts.slice(-3).join(' / ') : value) : `No ${role} selected`;
      node.title = value;
      node.dataset.path = value;
      node.setAttribute('aria-label', value || `No ${role} selected`);
      document.querySelectorAll(`[data-context-copy="${role}"]`).forEach(button => { button.disabled = !value; });
    }
  }

  function remember(role, value, derived = false) {
    if (!roles.has(role) || !value) return;
    if(window.bbProjectHub?.contextChanged(role,value)===false)return;
    const oldValue = read(key(role));
    if (role === 'dataset' && !derived) write('bb-dataset-derived-from', '');
    write(key(role), value);
    write(recentKey(role), JSON.stringify([value, ...recent(role).filter(item => item !== value)].slice(0, 6)));
    renderContext();
    if (role === 'dataset') {
      document.querySelectorAll('input[data-path-role="dataset"]').forEach(input => {
        if (input.value.trim() && input.value.trim() !== oldValue) return;
        if (input.value.trim() === value) return;
        input.value = value;
        input.dispatchEvent(new Event('input', {bubbles:true}));
      });
    }
    document.dispatchEvent(new CustomEvent('bb:path-context', {detail:{role, value}}));
  }

  async function deriveProjectDataset(project) {
    const path = project.replace(/[\\/]$/, '') + (project.includes('\\') ? '\\' : '/') + 'dataset';
    try {
      const response = await fetch('/api/list-dir?path=' + encodeURIComponent(path));
      const result = await response.json();
      if(read(key('project'))!==project)return;
      const note = document.getElementById('bb-context-note');
      if (response.ok && result.ok !== false) {
        const previousProject = read('bb-dataset-derived-from');
        if (!read(key('dataset')) || previousProject) {
          remember('dataset', result.path || path, true);
          write('bb-dataset-derived-from', project);
        }
        if (note) note.textContent = '';
      } else {
        if (read('bb-dataset-derived-from')) {
          const oldValue = read(key('dataset'));
          write(key('dataset'), '');
          write('bb-dataset-derived-from', '');
          renderContext();
          document.dispatchEvent(new CustomEvent('bb:path-context', {detail:{role:'dataset', value:''}}));
          document.querySelectorAll('input[data-path-role="dataset"]').forEach(input => {
            if (input.value.trim() === oldValue) {
              input.value = '';
              input.dispatchEvent(new Event('input', {bubbles:true}));
            }
          });
        }
        if (note) note.textContent = 'This project has no dataset folder.';
      }
    } catch (_) {
      const note = document.getElementById('bb-context-note');
      if (note) note.textContent = 'Dataset folder could not be checked.';
    }
  }

  function bindInputs(root = document) {
    root.querySelectorAll('input[data-path-role]').forEach(input => {
      if (input.dataset.pathBound === '1') return;
      input.dataset.pathBound = '1';
      const role = input.dataset.pathRole;
      if (!roles.has(role)) return;
      const linked = window.bbProjectHub?.bindPath(input,role);
      if (!linked && !input.value.trim() && role !== 'output') {
        const stored = read(key(role));
        if (stored) {
          input.value = stored;
          input.dispatchEvent(new Event('change', {bubbles:true}));
        }
      }
      input.addEventListener('change', () => {
        const value = input.value.trim();
        if (!value) return;
        remember(role, value);
        if (role === 'project' && read(key('project'))===value) deriveProjectDataset(value);
      });
    });
  }

  function init() {
    bindInputs();
    renderContext();
    document.addEventListener('bb:hub-refresh',renderContext);
    if (read(key('project')) && (!read(key('dataset')) || read('bb-dataset-derived-from'))) deriveProjectDataset(read(key('project')));
    document.querySelectorAll('[data-context-copy]').forEach(button => {
      let reset;
      button.addEventListener('click', async () => {
        const path = read(key(button.dataset.contextCopy));
        if (!path) return;
        const feedback = document.getElementById('bb-context-copy-feedback');
        const icon = button.querySelector('i');
        clearTimeout(reset);
        try {
          if (!navigator.clipboard) throw new Error('Clipboard unavailable');
          await navigator.clipboard.writeText(path);
          if (icon) icon.className = 'bi bi-check2';
          button.title = 'Copied';
          if (feedback) feedback.textContent = 'Path copied.';
        } catch (_) {
          if (icon) icon.className = 'bi bi-exclamation-circle';
          button.title = 'Copy failed; full path is available in the path tooltip';
          if (feedback) feedback.textContent = 'Could not copy path.';
        }
        reset = setTimeout(() => {
          if (icon) icon.className = 'bi bi-copy';
          button.title = `Copy ${button.dataset.contextCopy} path`;
        }, 1600);
      });
    });
    document.querySelectorAll('[data-context-change]').forEach(button => button.addEventListener('click', () => {
      const role = button.dataset.contextChange;
      if (role === 'project') {
        if(window.bbProjectHub?.openLibrary){window.bbProjectHub.openLibrary();return;}
        document.querySelector('[data-bs-target="#tab-tags"]')?.click();
        const focusProject=()=>{
          const input=document.getElementById('folder_tags');
          if(input && !input.checkVisibility())document.getElementById('left-drawer-project-toggle')?.click();
          input?.focus();
        };
        focusProject();
        document.addEventListener('bb:tool-loaded', event => {
          if (event.detail.tool === 'tags') focusProject();
        }, {once:true});
      } else if (role === 'dataset') {
        document.querySelector('[data-bs-target="#tab-health"]')?.click();
        document.getElementById('health-dataset')?.focus();
      }
    }));
  }
  window.bbPathContext = {recent, readRole: role => read(key(role)), remember, roleName, bindInputs, setProjectSnapshot,
    getProjectSnapshot: () => projectSnapshot?.root === read(key('project')) ? projectSnapshot : null};
  document.addEventListener('DOMContentLoaded', init);
})();
