(() => {
  document.addEventListener('DOMContentLoaded', () => {
    const rail = document.getElementById('bb-navbar-tools');
    const toggle = document.getElementById('bb-rail-toggle');
    const mobileToggle = document.getElementById('bb-rail-mobile-toggle');
    const compactSearch = rail?.querySelector('.bb-rail-compact-search');
    const backdrop = document.getElementById('bb-rail-backdrop');
    const search = document.getElementById('bb-tool-search');
    const menu = rail?.querySelector('.bb-tool-menu');
    if (!rail || !toggle || !mobileToggle || !backdrop || !menu) return;
    const media = window.matchMedia('(max-width: 991.98px)');
    const mobile = () => media.matches;
    const groups = [...menu.querySelectorAll('[data-bb-nav-group]')];
    const tabs = [...menu.querySelectorAll('[data-bs-toggle="tab"]')];
    const read = (key, fallback) => {
      try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (_) { return fallback; }
    };
    const write = (key, value) => {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {}
    };
    const groupKey = 'bb-rail-closed-groups';
    const savedGroups = read(groupKey, []);
    const closed = new Set(Array.isArray(savedGroups) ? savedGroups : []);
    let compact = read('bb-rail-collapsed', 0) === 1;
    const visible = node => !node.closest('[hidden]') && node.getClientRects().length > 0;
    const activeTab = () => tabs.find(tab => tab.classList.contains('active'));
    const label = tab => tab.getAttribute('aria-label') || tab.textContent.trim();

    function revealActive() {
      const group = activeTab()?.closest('[data-bb-nav-group]');
      if (group) closed.delete(group.dataset.bbNavGroup);
    }
    function renderGroups() {
      const compactDesktop = compact && !mobile();
      const query = compactDesktop ? '' : (search?.value || '').trim().toLowerCase();
      let matches = 0;
      groups.forEach(group => {
        const heading = group.querySelector('[data-bb-group-toggle]');
        const items = group.querySelector('.bb-nav-items');
        const categoryMatch = query && heading.textContent.trim().toLowerCase().includes(query);
        let count = 0;
        items.querySelectorAll('[data-bs-toggle="tab"]').forEach(tab => {
          const match = !query || categoryMatch || [label(tab),tab.textContent,tab.dataset.searchAlias||''].some(value=>value.toLowerCase().includes(query));
          tab.hidden = !match;
          if (match) count++;
        });
        matches += count;
        group.hidden = count === 0;
        const open = compactDesktop || !!query || !closed.has(group.dataset.bbNavGroup);
        items.hidden = !open;
        heading.setAttribute('aria-expanded', String(open));
        group.classList.toggle('has-active-tool', !!items.querySelector('.active'));
      });
      const empty = document.getElementById('bb-tool-search-empty');
      if (empty) empty.hidden = matches > 0;
      // Bootstrap keeps the active tab in the tab sequence. If a category or
      // search hides it, provide an accessible entry into the visible tools.
      const available = tabs.filter(tab => !tab.closest('[hidden]'));
      const entry = available.includes(activeTab()) ? activeTab() : available[0];
      tabs.forEach(tab => tab.tabIndex = tab === entry ? 0 : -1);
    }

    const updateToggle = (control, expanded, description, iconClass) => {
      control.setAttribute('aria-expanded', String(expanded));
      control.setAttribute('aria-label', description);
      control.title = description;
      const icon = control.querySelector('.bi');
      if (icon) icon.className = 'bi ' + iconClass;
    };
    const updateDesktopToggle = () => updateToggle(toggle, !compact,
      compact ? 'Expand sidebar' : 'Collapse sidebar',
      compact ? 'bi-layout-sidebar' : 'bi-layout-sidebar-inset');
    const updateMobileToggle = expanded => updateToggle(mobileToggle, expanded,
      expanded ? 'Close tools' : 'Open tools', expanded ? 'bi-x-lg' : 'bi-list');
    const close = (restoreFocus = false) => {
      document.body.classList.remove('bb-rail-open');
      backdrop.hidden = true;
      if (mobile()) {
        rail.inert = true;
        updateMobileToggle(false);
      }
      if (restoreFocus) (mobile() ? mobileToggle : toggle).focus();
    };
    const syncMode = () => {
      const focused = document.activeElement;
      document.body.classList.toggle('bb-rail-collapsed', compact && !mobile());
      updateDesktopToggle();
      if (mobile()) {
        rail.setAttribute('role', 'dialog');
        rail.setAttribute('aria-modal', 'true');
        close(rail.contains(focused));
      } else {
        document.body.classList.remove('bb-rail-open');
        backdrop.hidden = true;
        rail.inert = false;
        rail.removeAttribute('role');
        rail.removeAttribute('aria-modal');
        updateMobileToggle(false);
        if (focused === mobileToggle || focused?.closest('.bb-rail-close')) toggle.focus();
      }
      renderGroups();
    };
    // Only the mobile drawer starts below a measured header; desktop begins at y=0.
    const header = document.querySelector('.bb-top-nav');
    const measureHeader = () => {
      const height = header?.getBoundingClientRect().height;
      if (height > 0) document.documentElement.style.setProperty('--bb-rail-mobile-top', `${height}px`);
    };
    if (header && typeof ResizeObserver !== 'undefined') new ResizeObserver(measureHeader).observe(header);
    measureHeader();
    revealActive();
    syncMode();
    media.addEventListener('change', () => {
      document.body.classList.remove('bb-rail-animate');
      syncMode();
      measureHeader();
    });

    function setCompact(next) {
      if (mobile() || compact === next) return;
      compact = next;
      document.body.classList.add('bb-rail-animate');
      if (compact && search) search.value = '';
      if (!compact) revealActive();
      write('bb-rail-collapsed', compact ? 1 : 0);
      syncMode();
    }
    toggle.addEventListener('click', () => setCompact(!compact));
    compactSearch?.addEventListener('click', () => {
      setCompact(false);
      search?.focus();
    });
    mobileToggle.addEventListener('click', () => {
      if (!mobile()) return;
      if (document.body.classList.contains('bb-rail-open')) return close(true);
      document.body.classList.add('bb-rail-open');
      backdrop.hidden = false;
      rail.inert = false;
      updateMobileToggle(true);
      search?.focus();
    });
    backdrop.addEventListener('click', () => close(true));
    rail.querySelector('.bb-rail-close')?.addEventListener('click', () => close(true));
    document.addEventListener('keydown', event => {
      if (!mobile() || !document.body.classList.contains('bb-rail-open')) return;
      if (event.key === 'Escape') { event.preventDefault(); close(true); return; }
      if (event.key !== 'Tab') return;
      const focusable = [...rail.querySelectorAll('button:not(:disabled), input:not(:disabled), a[href]')]
        .filter(element => element.tabIndex >= 0 && visible(element));
      if (!focusable.length) return;
      const first = focusable[0], last = focusable.at(-1);
      if (event.shiftKey && (document.activeElement === first || !rail.contains(document.activeElement))) {
        event.preventDefault(); last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || !rail.contains(document.activeElement))) {
        event.preventDefault(); first.focus();
      }
    });
    document.addEventListener('focusin', event => {
      if (mobile() && document.body.classList.contains('bb-rail-open') && !rail.contains(event.target)) search?.focus();
    });
    // Limit tablist arrow navigation to visible items, not collapsed groups.
    menu.addEventListener('keydown', event => {
      const tab = event.target.closest('[role="tab"]');
      if (!tab || !['ArrowDown','ArrowUp','ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
      const available = tabs.filter(visible);
      if (!available.length) return;
      event.preventDefault();
      event.stopPropagation();
      const index = available.indexOf(tab);
      const next = event.key === 'Home' ? available[0] : event.key === 'End' ? available.at(-1)
        : available[(index + (['ArrowDown','ArrowRight'].includes(event.key) ? 1 : -1) + available.length) % available.length];
      next.focus();
      bootstrap.Tab.getOrCreateInstance(next).show();
    }, true);
    rail.addEventListener('click', event => {
      const heading = event.target.closest('[data-bb-group-toggle]');
      if (heading) {
        if (search?.value.trim()) search.value = '';
        const id = heading.closest('[data-bb-nav-group]').dataset.bbNavGroup;
        if (closed.has(id)) closed.delete(id); else closed.add(id);
        write(groupKey, [...closed]);
        renderGroups();
        return;
      }
      if (event.target.closest('[data-bs-toggle="tab"]') && mobile()) close(true);
    });
    document.addEventListener('click', event => {
      const target = event.target.closest('[data-bb-target]')?.dataset.bbTarget;
      if (target) tabs.find(tab => tab.dataset.bsTarget === target)?.click();
    });
    const recentKey = 'bb-recent-tabs';
    const renderRecent = () => {
      const wrap = document.getElementById('bb-recent-tools');
      if (!wrap) return;
      const targets = read(recentKey, []);
      wrap.replaceChildren();
      const descriptions = {
        '#tab-tags':'Edit and manage captions', '#tab-health':'Inspect dataset issues',
        '#tab-webp':'Convert images to PNG', '#tab-batch':'Adjust images in batches',
        '#tab-blur-brush':'Blur selected image regions', '#tab-color-brush':'Paint and recolor images',
        '#tab-palette-helper':'Build character color palettes', '#tab-epub-extractor':'Extract ebook images',
        '#tab-webtoon':'Extract individual panels', '#tab-merge':'Combine grouped images',
        '#tab-rename':'Flatten and rename files', '#tab-combine':'Combine dataset folders',
        '#tab-normalize':'Normalize caption tags', '#tab-offline-tagger':'Generate tag suggestions',
        '#tab-clip-tokens':'Inspect caption token counts', '#tab-pipeline':'Run dataset workflows',
        '#tab-tag-wiki':'Explore and reference tags', '#tab-settings':'Application preferences'
      };
      (Array.isArray(targets) ? targets : []).filter(target => !['#tab-home','#tab-guide'].includes(target)).slice(0,4).forEach(target => {
        const source = tabs.find(tab => tab.dataset.bsTarget === target);
        if (!source) return;
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'bb-home-tool';
        button.dataset.bbTarget = target;
        button.dataset.category = source.closest('[data-bb-nav-group]')?.dataset.bbNavGroup || '';
        const iconWrap = document.createElement('span'); iconWrap.className = 'bb-home-tool-icon';
        const icon = source.querySelector('i')?.cloneNode(true) || document.createElement('i');
        if (!icon.className) icon.className = 'bi bi-grid';
        icon.setAttribute('aria-hidden','true'); iconWrap.appendChild(icon);
        const copy = document.createElement('span'); copy.className = 'bb-home-tool-copy';
        const name = document.createElement('span'); name.className = 'bb-home-tool-name'; name.textContent = label(source);
        const desc = document.createElement('span'); desc.className = 'bb-home-muted'; desc.textContent = descriptions[target] || 'Open tool';
        copy.append(name,desc);
        const arrow = document.createElement('i'); arrow.className = 'bi bi-chevron-right bb-home-tool-chevron'; arrow.setAttribute('aria-hidden','true');
        button.append(iconWrap,copy,arrow); wrap.appendChild(button);
      });
      if (!wrap.childElementCount) {
        const empty = document.createElement('p'); empty.className = 'bb-home-muted mb-0';
        empty.textContent = 'No recent tools yet. Choose a tool from the sidebar.'; wrap.appendChild(empty);
      }
    };
    renderRecent();
    rail.addEventListener('shown.bs.tab', event => {
      const target = event.target?.dataset.bsTarget;
      if (!target) return;
      revealActive();
      write(groupKey, [...closed]);
      if (search?.value.trim() && event.target.hidden) search.value = '';
      renderGroups();
      if (['#tab-home', '#tab-guide'].includes(target)) return;
      let targets = read(recentKey, []);
      if (!Array.isArray(targets)) targets = [];
      write(recentKey, [target, ...targets.filter(item => item !== target)].slice(0, 4));
      renderRecent();
    });
    search?.addEventListener('input', renderGroups);
    search?.addEventListener('keydown', event => {
      if (event.key === 'Enter') {
        const match = tabs.find(visible);
        if (match) { event.preventDefault(); match.click(); if (!mobile()) match.focus(); }
      }
    });
  });
})();
