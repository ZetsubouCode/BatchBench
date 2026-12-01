(() => {
  'use strict';
  const modal = document.getElementById('tagging-quiz-modal');
  if (!modal) return;
  const svgNamespace = 'http://www.w3.org/2000/svg';
  function icon(name){
    const svg = document.createElementNS(svgNamespace, 'svg');
    const use = document.createElementNS(svgNamespace, 'use');
    svg.classList.add('quiz-icon');
    svg.setAttribute('aria-hidden', 'true');
    use.setAttribute('href', `#quiz-icon-${name}`);
    svg.append(use);
    return svg;
  }

  const selector = '[data-quiz-tip]';
  const tagChip = '.quiz-chip';
  let owner, tooltip, pinned, tipTimer;
  function hideTip(){
    clearTimeout(tipTimer);
    tooltip?.dispose();
    owner?.removeAttribute('aria-describedby');
    owner = tooltip = null;
    pinned = false;
  }
  function showTip(target){
    if (!target?.dataset.quizTip || pinned) return;
    clearTimeout(tipTimer);
    if (owner === target) return;
    hideTip();
    owner = target;
    tooltip = new bootstrap.Tooltip(target, {
      trigger: 'manual',
      container: document.fullscreenElement || document.body,
      boundary: 'viewport',
      customClass: target.matches(tagChip) ? 'quiz-tooltip quiz-tag-tooltip' : 'quiz-tooltip',
      animation: false,
      offset: [0, 5],
      title: () => target.dataset.quizTip,
    });
    tooltip.show();
    tooltip.tip?.addEventListener('pointerenter', () => clearTimeout(tipTimer));
    tooltip.tip?.addEventListener('pointerleave', scheduleTipHide);
  }
  function scheduleTipHide(){
    if (pinned || owner === document.activeElement) return;
    clearTimeout(tipTimer);
    tipTimer = setTimeout(hideTip, 120);
  }
  modal.addEventListener('pointerover', event => {
    const target = event.target.closest(selector);
    if (event.pointerType !== 'touch' && !target?.contains(event.relatedTarget)) showTip(target);
  });
  modal.addEventListener('pointerout', event => {
    if (pinned || !owner?.contains(event.target) || owner.contains(event.relatedTarget)) return;
    if (owner.matches(tagChip)) hideTip();
    else scheduleTipHide();
  });
  modal.addEventListener('focusin', event => showTip(event.target.closest(selector)));
  modal.addEventListener('focusout', event => {
    if (!pinned && event.target === owner) hideTip();
  });
  modal.addEventListener('click', event => {
    const target = event.target.closest('[data-quiz-help]');
    if (!target) return;
    if (owner === target && pinned) hideTip();
    else {
      if (pinned) hideTip();
      showTip(target);
      pinned = !!tooltip;
    }
  });

  const more = modal.querySelector('.quiz-desktop-more');
  const moreTrigger = more.querySelector('summary');
  const sessionActions = document.getElementById('tagging-quiz-session-actions');
  const compact = matchMedia('(max-width: 1130px)');
  function syncFooter(){
    const restoreFocus = sessionActions.contains(document.activeElement) ? document.activeElement : null;
    if (compact.matches) {
      more.append(sessionActions);
      more.open = !!restoreFocus;
    } else {
      more.after(sessionActions);
      more.open = false;
    }
    restoreFocus?.focus({preventScroll: true});
  }
  compact.addEventListener('change', syncFooter);
  syncFooter();
  document.addEventListener('pointerdown', event => {
    if (owner && !owner.contains(event.target) && !tooltip?.tip?.contains(event.target)) hideTip();
    if (more.open && !more.contains(event.target)) more.open = false;
  });
  more.addEventListener('click', event => {
    if (!event.target.closest('#tagging-quiz-session-actions button')) return;
    more.open = false;
    if (modal.classList.contains('show')) moreTrigger.focus({preventScroll: true});
  });
  modal.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || event.shiftKey || (!owner && !more.open)) return;
    if (owner) hideTip();
    else {
      more.open = false;
      moreTrigger.focus({preventScroll: true});
    }
    event.preventDefault();
    event.stopPropagation();
  });

  const notice = document.getElementById('tagging-quiz-notification');
  let noticeTimer;
  function notify(message, tone = 'success'){
    clearTimeout(noticeTimer);
    notice.textContent = message;
    notice.dataset.tone = tone;
    noticeTimer = setTimeout(() => { notice.textContent = ''; }, 4800);
  }
  modal.addEventListener('hidden.bs.modal', () => {
    hideTip();
    more.open = false;
    clearTimeout(noticeTimer);
    notice.textContent = '';
  });
  document.addEventListener('fullscreenchange', hideTip);

  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  function chipFeedback(chip, leaving = false){
    if (!chip || reduceMotion.matches) return;
    if (!leaving) {
      chip.animate([{transform: 'scale(.98)', opacity: .8}, {transform: 'scale(1)', opacity: 1}], 150);
      return;
    }
    const {top, left, width, height} = chip.getBoundingClientRect();
    const ghost = chip.cloneNode(true);
    ghost.inert = true;
    ghost.setAttribute('aria-hidden', 'true');
    ghost.classList.add('quiz-chip-exit');
    Object.assign(ghost.style, {top: `${top}px`, left: `${left}px`, width: `${width}px`, height: `${height}px`});
    modal.append(ghost);
    const animation = ghost.animate([{opacity: .55}, {transform: 'scale(.96)', opacity: 0}], 155);
    animation.onfinish = animation.oncancel = () => ghost.remove();
  }

  function applyTagColor(chip, color){
    if (!color) return;
    chip.style.setProperty('--quiz-source-bg', color.bg);
    chip.style.setProperty('--quiz-source-border', color.border);
    chip.style.setProperty('--quiz-source-text', color.text);
  }

  function renderRecommendations(host, groups, selected, render, onToggle){
    if (owner && host.contains(owner)) hideTip();
    host.replaceChildren();
    const visibleTags = new Set([...new Set([...groups.values()].flatMap(group => group.tags))].slice(0, 24));
    let groupIndex = 0;
    groups.forEach(({label, color, tags}, key) => {
      const group = document.createElement('div');
      group.className = 'quiz-recommend-group';
      group.dataset.category = key;
      const header = document.createElement('button');
      header.type = 'button';
      header.className = 'quiz-group-heading';
      const name = document.createElement('strong');
      name.textContent = label;
      const count = document.createElement('span');
      count.className = 'quiz-meta';
      count.textContent = `${tags.length} ${tags.length === 1 ? 'tag' : 'tags'}`;
      header.append(name, count, icon('chevron'));
      const panel = document.createElement('div');
      panel.className = 'quiz-group-panel';
      panel.id = `quiz-recommend-group-${++groupIndex}`;
      header.setAttribute('aria-controls', panel.id);
      const chips = document.createElement('div');
      chips.className = 'quiz-group-chips';
      const syncGroup = () => {
        const open = !render.collapsed.has(key);
        header.setAttribute('aria-expanded', String(open));
        panel.inert = !open;
      };
      header.addEventListener('click', () => {
        if (render.collapsed.has(key)) render.collapsed.delete(key);
        else render.collapsed.add(key);
        syncGroup();
      });
      tags.forEach(tag => {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'quiz-chip';
        chip.dataset.tag = tag;
        const selectedCategory = selected.get(tag);
        chip.dataset.quizTip = selectedCategory && selectedCategory.key !== key
          ? `${label} · Selected in ${selectedCategory.label}` : label;
        chip.setAttribute('aria-label', `${tag}, ${label}`);
        applyTagColor(chip, color);
        chip.setAttribute('aria-pressed', String(!!selectedCategory));
        if (selectedCategory) chip.append(icon('check'));
        const tagLabel = document.createElement('span');
        tagLabel.textContent = tag;
        chip.append(tagLabel);
        chip.hidden = !render.expanded && !selectedCategory && !visibleTags.has(tag);
        chip.addEventListener('click', () => onToggle(chip, tag, key));
        chips.append(chip);
      });
      group.hidden = !chips.querySelector('button:not([hidden])');
      panel.append(chips);
      group.append(header, panel);
      syncGroup();
      host.append(group);
    });
  }

  window.BatchBenchGuidedTagging = {icon, notify, chipFeedback, applyTagColor, renderRecommendations, hideTipWithin: root => {
    if (owner && root.contains(owner)) hideTip();
  }};
})();
