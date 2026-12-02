/* Desktop controls share the existing tagging actions and session model. */
(() => {
  'use strict';
  const get = id => document.getElementById(id);

  window.BatchBenchTagWorkspace = {
    tagLimit:40,
    glossaryResults(rows, query, category, limit) {
      const normalize = value => String(value || '').replace(/_+/g, ' ').replace(/\s+/g, ' ').trim().toLowerCase();
      const search = normalize(query);
      const seen = new Set();
      const matches = rows.filter(row => {
        const key = normalize(row.tag);
        if (!key || (category !== '__all__' && row.category !== category) || !key.includes(search) || seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      return {rows: matches.slice(0, limit), total: matches.length};
    },
    progress(segments, entry) {
      const resolved = segments.map(segment => {
        const state = entry?.segments?.[segment.id];
        return !!state && !!(state.skipped || state.selected?.length || state.manual?.length);
      });
      const first = resolved.indexOf(false);
      return {resolved, unlocked:first < 0 ? Math.max(0,segments.length - 1) : first};
    },

    install({tagging, management, rail, bridge, move, moveFolder, selectedFolder, renderTags, refreshTemp, previewBatch, refreshBatch, uploadImages}) {
      this.refreshBatch=refreshBatch;
      const context = document.createElement('div');
      context.className = 'te-context';
      context.innerHTML = `
        <strong id="te-project-name">Tag Editor</strong>
        <span class="te-context-path" id="te-project-path" tabindex="0">Choose a project</span>
        <span class="te-context-status" id="te-project-state" role="status">Setup needed</span>`;
      rail.prepend(context);
      rail.append(get('te-project-state'));
      tagging.hidden = false;
      management.hidden = false;
      get('workdir-send-selected').hidden = true;
      const source = management.querySelector('.gallery-section');
      const workspace = management.querySelector('.workdir-panel');
      const right = management.querySelector('.tag-editor-right');
      const shell = management.closest('.tag-editor-shell');
      const batch = management.querySelector('.advanced-tool-panel');
      const exportPanel = management.querySelector('.dataset-export-panel');
      batch.id = 'te-batch-operations';
      try { batch.open = localStorage.getItem('bb.tags.batch.open') !== 'false'; } catch (_) { batch.open = true; }
      batch.addEventListener('toggle',()=>{try {localStorage.setItem('bb.tags.batch.open',String(batch.open));} catch (_) {}});
      batch.querySelector('.advanced-tool-chevron').innerHTML = '<span class="te-badge" id="te-batch-count">Captions not scanned</span><i class="bi bi-chevron-down" aria-hidden="true"></i>';
      shell.append(batch, exportPanel);
      const heading = workspace.querySelector('.fw-semibold');
      heading.textContent = 'Staging Workspace';
      // One spatially connected workspace; the right edge is itself the trigger.
      const shared = document.createElement('div');
      shared.className = 'te-dual-heading';
      shared.innerHTML = '<h5>Dataset Workspace</h5><span class="small text-muted">dataset/ <i class="bi bi-arrow-left-right mx-1" aria-hidden="true"></i> dataset/_temp/</span>';
      management.prepend(shared);
      const shelf = document.createElement('aside');
      shelf.className = 'te-staging-shelf';
      shelf.id = 'te-staging-shelf';
      shelf.setAttribute('aria-label','Collapsed staging workspace');
      shelf.innerHTML = `
        <button type="button" id="te-workspace-toggle" class="te-shelf-open" aria-controls="tag-editor-sidebar">
          <i class="bi bi-folder2-open te-shelf-icon" aria-hidden="true"></i>
          <span class="te-shelf-name">Staging</span>
          <span id="te-staged-count" class="te-shelf-count">—</span>
          <span class="te-shelf-unit">images</span>
          <span class="te-shelf-preview" id="te-shelf-preview" aria-hidden="true"></span>
          <span class="te-shelf-empty" id="te-shelf-empty"><i class="bi bi-box-arrow-in-down" aria-hidden="true"></i><span>Drop images here</span></span>
          <span class="te-shelf-expand"><i class="bi bi-chevron-left" aria-hidden="true"></i><span>Expand</span></span>
        </button>
        <button type="button" id="te-shelf-mode" class="te-pane-icon" aria-label="Minimize staging shelf" title="Minimize staging shelf"><i class="bi bi-chevron-bar-right" aria-hidden="true"></i></button>`;
      management.insertBefore(shelf,right);
      const open = get('te-workspace-toggle');
      const shelfMode = get('te-shelf-mode');
      const sourceHead = source.querySelector(':scope > .d-flex');
      const sourceActions = get('gallery-refresh').parentElement;
      const upload = get('gallery-drop');
      upload.classList.remove('mt-3');
      const fileInput = get('gallery-upload-input');
      upload.replaceChildren();
      upload.innerHTML = '<i class="bi bi-plus-lg" aria-hidden="true"></i> <span>Add images</span>';
      upload.append(fileInput);
      sourceActions.prepend(upload);
      get('gallery-refresh').innerHTML='<i class="bi bi-arrow-clockwise" aria-hidden="true"></i>';
      get('gallery-refresh').title='Refresh dataset images';
      get('gallery-refresh').setAttribute('aria-label','Refresh dataset images');

      const toolbar=source.querySelector('.gallery-toolbar');
      const primary=document.createElement('div'); primary.className='te-browser-find'; primary.setAttribute('role','group'); primary.setAttribute('aria-label','Find images');
      const secondary=document.createElement('div'); secondary.className='te-browser-display'; secondary.setAttribute('role','group'); secondary.setAttribute('aria-label','Display and loading');
      const sortGroup=get('gallery-sort').closest('.input-group');
      sortGroup.classList.add('te-sort-control');
      sortGroup.querySelector('.input-group-text').innerHTML='<i class="bi bi-sort-down" aria-hidden="true"></i>';
      primary.append(get('gallery-filename-search'),get('gallery-caption-filter'),sortGroup,get('gallery-clear-filters'));
      // getElementById only finds connected nodes. Move the counter while it is
      // still attached, before transferring the other controls to the new toolbar.
      const count = toolbar.querySelector('#gallery-count');
      count.classList.add('te-pane-count');
      sourceHead.firstElementChild.append(count);
      secondary.append(...toolbar.children);
      const settings=document.createElement('details');settings.className='te-view-settings';
      settings.innerHTML='<summary class="te-pane-icon" aria-label="View settings" title="View settings"><i class="bi bi-sliders" aria-hidden="true"></i><span class="visually-hidden">View settings</span></summary>';
      settings.append(secondary); primary.append(settings);toolbar.append(primary);
      document.addEventListener('pointerdown',event=>{if(settings.open&&!settings.contains(event.target))settings.open=false;});
      settings.addEventListener('keydown',event=>{if(event.key==='Escape'){settings.open=false;settings.querySelector('summary').focus();}});
      let mode='peek', lastCollapsed='peek', ratio=60, userMode=false, narrow=false;
      try {
        const saved=localStorage.getItem('bb.tags.workspace.mode');
        if(['mini','peek','full'].includes(saved)){mode=saved;userMode=true;}
        else if(localStorage.getItem('bb.tags.workspace.open')==='true'){mode='full';userMode=true;}
        const previous=localStorage.getItem('bb.tags.workspace.collapsed');
        if(['mini','peek'].includes(previous))lastCollapsed=previous;
        const stored=Number(localStorage.getItem('bb.tags.workspace.ratio'));
        if(stored>=35&&stored<=65)ratio=stored;
      } catch (_) {}
      const divider=document.createElement('div');divider.className='te-divider';
      divider.innerHTML='<div id="te-resize" role="separator" tabindex="0" aria-label="Resize Dataset Browser and Staging Workspace" aria-orientation="vertical" aria-valuemin="35" aria-valuemax="100" title="Drag to resize; double-click or Home resets; End minimizes"><span></span></div>';
      management.insertBefore(divider,shelf);
      const handle=get('te-resize');
      const size=(value,persist=true)=>{
        ratio=Math.min(65,Math.max(35,value));
        management.style.setProperty('--te-source-size',ratio+'fr');
        management.style.setProperty('--te-temp-size',(100-ratio)+'fr');
        if(mode==='full'){
          handle.setAttribute('aria-valuenow',String(Math.round(ratio)));
          handle.setAttribute('aria-valuetext',Math.round(ratio)+' percent dataset width');
        }
        if(persist){try{localStorage.setItem('bb.tags.workspace.ratio',String(ratio));}catch(_){}}
      };
      const setMode=(next,persist=true)=>{
        if(!['mini','peek','full'].includes(next))return;
        mode=next;
        if(next!=='full')lastCollapsed=next;
        const effective=next==='peek'&&narrow?'mini':next;
        management.dataset.stagingMode=effective;
        management.classList.toggle('te-workspace-open',next==='full');
        right.hidden=next!=='full'; shelf.hidden=next==='full';
        open.setAttribute('aria-expanded',String(next==='full'));
        open.title='Expand staging workspace';
        open.setAttribute('aria-label',`Expand staging workspace, ${this.tempData?this.stagedCount+' staged images':'count pending'}`);
        shelfMode.title=narrow?'Expand staging workspace':effective==='mini'?'Show staging preview':'Minimize staging shelf';
        shelfMode.setAttribute('aria-label',shelfMode.title);
        shelfMode.innerHTML='<i class="bi '+(effective==='mini'?'bi-chevron-bar-left':'bi-chevron-bar-right')+'" aria-hidden="true"></i>';
        handle.setAttribute('aria-valuenow',String(next==='full'?Math.round(ratio):effective==='peek'?85:100));
        handle.setAttribute('aria-valuetext',next==='full'?Math.round(ratio)+' percent dataset width':effective==='peek'?'Staging preview':'Staging minimized');
        if(persist){
          userMode=true;
          try{localStorage.setItem('bb.tags.workspace.mode',next);localStorage.setItem('bb.tags.workspace.collapsed',lastCollapsed);localStorage.setItem('bb.tags.workspace.open',String(next==='full'));}catch(_){}
        }
      };
      this.open=value=>setMode(value?'full':lastCollapsed);
      this.setStagingMode=setMode;
      const close=document.createElement('button');close.type='button';close.id='te-staging-collapse';close.className='te-pane-icon';close.title='Collapse staging workspace';close.setAttribute('aria-label',close.title);close.innerHTML='<i class="bi bi-layout-sidebar-inset-reverse" aria-hidden="true"></i>';
      close.addEventListener('click',()=>{this.open(false);open.focus();});
      workspace.querySelector('.workdir-head').append(close);
      const focusButton=(id,label,icon,value,parent)=>{
        const button=document.createElement('button');button.type='button';button.id=id;button.className='te-pane-icon te-pane-focus';button.title=label;button.setAttribute('aria-label',label);button.innerHTML='<i class="bi '+icon+'" aria-hidden="true"></i>';
        button.addEventListener('click',()=>size(value));parent.append(button);
      };
      focusButton('te-source-focus','Expand Dataset Browser','bi-arrows-angle-expand',65,sourceActions);
      focusButton('te-temp-focus','Expand Staging Workspace','bi-arrows-angle-expand',35,workspace.querySelector('.workdir-head'));
      open.addEventListener('click',()=>{this.open(true);close.focus();});
      shelfMode.addEventListener('click',()=>{if(narrow){this.open(true);close.focus();}else setMode(mode==='mini'?'peek':'mini');});
      size(ratio,false);setMode(mode,false);
      const updateWidth=()=>{
        const width=management.getBoundingClientRect().width;
        if(!width)return;
        const nextNarrow=width<880;
        management.classList.toggle('te-stacked',width<1000);
        management.classList.toggle('te-compact-shelf',width<550);
        if(narrow!==nextNarrow){narrow=nextNarrow;setMode(userMode?mode:narrow?'mini':'peek',false);}
      };
      if(typeof ResizeObserver==='function')new ResizeObserver(updateWidth).observe(management);
      updateWidth();
      handle.addEventListener('dblclick',()=>{setMode('full');size(60);});
      handle.addEventListener('keydown',event=>{
        if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
        event.preventDefault();
        if(event.key==='Home'){setMode('full');size(60);return;}
        if(event.key==='End'){setMode('mini');return;}
        if(mode==='full'){
          if(event.key==='ArrowRight'&&ratio>=65){setMode('peek');return;}
          size(ratio+(event.key==='ArrowLeft'?-5:5));
        }else if(event.key==='ArrowLeft'){
          if(mode==='mini'&&!narrow)setMode('peek');else{setMode('full');size(65);}
        }else setMode('mini');
      });
      let drag=null;
      handle.addEventListener('pointerdown',event=>{
        if(event.button!==0)return;
        drag={mode,ratio,lastCollapsed,x:event.clientX};handle.setPointerCapture(event.pointerId);event.preventDefault();
      });
      handle.addEventListener('pointermove',event=>{
        if(!drag||!handle.hasPointerCapture(event.pointerId)||Math.abs(event.clientX-drag.x)<4)return;
        const bounds=management.getBoundingClientRect();
        const remaining=bounds.right-event.clientX;
        if(remaining<=64)setMode('mini',false);
        else if(remaining<=230&&!narrow)setMode('peek',false);
        else {setMode('full',false);size(100*(event.clientX-bounds.left)/bounds.width,false);}
      });
      handle.addEventListener('pointerup',event=>{
        if(!drag)return;
        const previous=drag;drag=null;
        if(handle.hasPointerCapture(event.pointerId))handle.releasePointerCapture(event.pointerId);
        if(Math.abs(event.clientX-previous.x)>=4){setMode(mode);size(ratio);}
        else {setMode(previous.mode,false);lastCollapsed=previous.lastCollapsed;size(previous.ratio,false);}
      });
      const cancelResize=()=>{if(drag){const previous=drag;drag=null;setMode(previous.mode,false);lastCollapsed=previous.lastCollapsed;size(previous.ratio,false);}};
      handle.addEventListener('pointercancel',cancelResize);
      handle.addEventListener('lostpointercapture',cancelResize);
      this.renderShelf=()=>{
        const data=this.tempData;
        const known=!!data;
        const total=known?data.total:0;
        const failed=!!this.tempError;
        get('te-staged-count').textContent=known?String(total):'—';
        const preview=get('te-shelf-preview');preview.replaceChildren();
        if(known){
          for(const item of data.items.slice(0,3)){
            const image=document.createElement('img');image.loading='lazy';image.alt='';image.title=item.name||item.rel;
            image.src='/api/tags/image?folder='+encodeURIComponent(data.root)+'&area=temp&path='+encodeURIComponent(item.rel);
            image.addEventListener('error',()=>image.classList.add('te-shelf-broken'));
            preview.append(image);
          }
          if(total>3){const remaining=document.createElement('span');remaining.textContent='+'+(total-3)+' more';preview.append(remaining);}
        }
        const empty=get('te-shelf-empty');
        empty.hidden=known&&total>0;
        empty.querySelector('span').textContent=failed?'Scan failed · expand to retry':known?'Drop images here':'Checking staging…';
        shelf.dataset.inventory=failed?'error':known?(total?'populated':'empty'):'unknown';
        open.setAttribute('aria-label','Expand staging workspace, '+(failed?'inventory unavailable':known?total+' staged images':'count pending'));
      };
      // File moves use the app MIME types only; operating-system drops never become moves.
      let dragOrigin=null;
      document.addEventListener('dragstart',event=>{
        const card=event.target.closest?.('.gallery-card,.te-temp-card');
        if(!card||!management.contains(card))return;
        dragOrigin=card.classList.contains('te-temp-card')?'staging':'dataset';
        let count=1;
        try{const rels=JSON.parse(event.dataTransfer.getData('application/x-bb-files')||'[]');if(Array.isArray(rels)&&rels.length)count=rels.length;}catch(_){}
        const noun=count===1?'image':count+' images';
        workspace.dataset.dropLabel=shelf.dataset.dropLabel='Release to stage '+noun;
        source.dataset.dropLabel='Release to return '+noun;
      });
      for (const [panel,dst,staging] of [[source,'',false],[workspace,'_temp',true],[shelf,'_temp',true]]) {
        panel.dataset.dropLabel = staging ? 'Release to stage images in dataset/_temp/' : 'Release to return images to dataset/';
        const drop = staging ? get('workdir-temp-drop') : get('workdir-root-drop');
        if(panel!==shelf){panel.prepend(drop);drop.textContent=panel.dataset.dropLabel;drop.hidden=true;}
        const compatible = event => !this.operationBusy && (!dragOrigin || dragOrigin===(staging?'dataset':'staging')) && [...event.dataTransfer.types].some(type=>(panel===shelf?['application/x-bb-files','application/x-bb-file']:['application/x-bb-files','application/x-bb-file','application/x-bb-dir']).includes(type));
        panel.addEventListener('dragover',event=>{
          if(event.target.closest('.workdir-row'))return;
          if (!staging && event.dataTransfer.types.includes('Files') && !compatible(event) && !this.operationBusy) {
            event.preventDefault();event.dataTransfer.dropEffect='copy';panel.classList.add('te-upload-active');return;
          }
          event.preventDefault();
          const valid = compatible(event); event.dataTransfer.dropEffect=valid?'move':'none';
          panel.classList.toggle('te-drop-active',valid); panel.classList.toggle('te-drop-invalid',!valid);
        });
        panel.addEventListener('dragleave',event=>{if(!panel.contains(event.relatedTarget)) panel.classList.remove('te-drop-active','te-drop-invalid','te-upload-active');});
        panel.addEventListener('drop',event=>{
          if (event.target.closest('.workdir-row')) return;
          event.preventDefault(); event.stopPropagation(); panel.classList.remove('te-drop-active','te-drop-invalid','te-upload-active');
          if(!staging&&!compatible(event)&&!this.operationBusy&&event.dataTransfer.files.length){uploadImages?.(event.dataTransfer.files);return;}
          if (!compatible(event)) return;
          let rels=[];
          try {rels=JSON.parse(event.dataTransfer.getData('application/x-bb-files')||'[]');} catch (_) {}
          const single=event.dataTransfer.getData('application/x-bb-file');
          if(!Array.isArray(rels))rels=[];
          if(!rels.length && single) rels=[single];
          rels=rels.filter(rel=>typeof rel==='string' && rel && (staging ? !/^_temp\//i.test(rel) : /^_temp\//i.test(rel)));
          if(rels.length) {move(rels,dst);return;}
          const folder=event.dataTransfer.getData('application/x-bb-dir'); if(folder&&panel!==shelf) moveFolder(folder,dst);
        },true);
      }
      document.addEventListener('dragend',()=>{dragOrigin=null;[source,workspace,shelf].forEach(panel=>panel.classList.remove('te-drop-active','te-drop-invalid','te-upload-active'));});
      const datasetMaintenance=document.createElement('details'); datasetMaintenance.className='te-maintenance';
      datasetMaintenance.innerHTML='<summary>Dataset Maintenance <i class="bi bi-chevron-down" aria-hidden="true"></i></summary><div class="small text-muted">Select a dataset folder below. Delete asks for confirmation.</div>';
      const folderActions=get('workdir-actions') || workspace.querySelector('.workdir-actions');
      const cleanup=document.createElement('div'); cleanup.className='te-maintenance-actions';
      cleanup.innerHTML='<button type="button" id="te-flatten-dataset" class="btn btn-sm btn-outline-warning">Return subfolder files to dataset root</button>';
      cleanup.append(get('workdir-cleanup-subdirs'),get('workdir-delete'));
      datasetMaintenance.append(get('workdir-tree'),folderActions,cleanup);
      source.append(datasetMaintenance);
      get('workdir-delete').textContent='Delete selected folder';
      get('workdir-cleanup-subdirs').textContent='Remove empty folders';
      get('workdir-cleanup-subdirs').className='btn btn-sm btn-outline-light';
      workspace.querySelector('.workdir-quick-grid').hidden=true;
      get('workdir-move-all-temp').textContent='Move staged files into a new dataset folder';
      get('workdir-return-temp').textContent='Return All to dataset folders';
      workspace.querySelector('.workdir-temp-meta > div:first-child').textContent='Staged images';
      const selectionNote=source.querySelector('.gallery-selection-note');selectionNote.textContent='';selectionNote.title='Drag selected images to Staging Workspace or a dataset folder.';selectionNote.className='gallery-selection-note te-selection-help';selectionNote.innerHTML='<i class="bi bi-info-circle" aria-hidden="true"></i>';selectionNote.tabIndex=0;selectionNote.setAttribute('aria-label',selectionNote.title);
      const tempTools=document.createElement('div'); tempTools.className='te-temp-tools';
      tempTools.innerHTML=`<input id="te-temp-search" type="search" class="form-control form-control-sm" aria-label="Search staged filenames" placeholder="Find staged filename">
        <select id="te-temp-sort" class="form-select form-select-sm" aria-label="Sort staged images"><option value="az">Name A–Z</option><option value="za">Name Z–A</option><option value="new">Newest first</option></select>
        <select id="te-temp-folder" class="form-select form-select-sm" aria-label="Browse staged folders"><option value="">All staged folders</option></select>
        <button type="button" class="btn btn-sm btn-outline-light" id="te-temp-select">Select visible</button>
        <button type="button" class="btn btn-sm btn-outline-info" id="te-temp-return" disabled>Return Selected</button>
        <span id="te-temp-selection" role="status">0 selected</span>`;
      get('workdir-temp-list').before(tempTools);
      this.tempSelected=new Set();
      ['te-temp-search','te-temp-sort','te-temp-folder'].forEach(id=>get(id).addEventListener('input',()=>this.renderTemp()));
      get('te-temp-select').addEventListener('click',()=>{
        const all=this.tempVisible.every(item=>this.tempSelected.has(item.rel));
        this.tempVisible.forEach(item=>all?this.tempSelected.delete(item.rel):this.tempSelected.add(item.rel)); this.renderTemp();
      });
      get('te-temp-return').addEventListener('click',()=>move([...this.tempSelected].map(rel=>`_temp/${rel}`),''));
      const toFolder=document.createElement('button');toFolder.type='button';toFolder.id='te-temp-to-folder';toFolder.className='btn btn-sm btn-outline-light';toFolder.textContent='Move Selected to Folder';
      toFolder.title='Choose a destination in Dataset folder maintenance first; no folder selected means dataset root.';
      toFolder.addEventListener('click',()=>move([...this.tempSelected].map(rel=>`_temp/${rel}`),selectedFolder()||''));tempTools.append(toFolder);
      const more=document.createElement('button'); more.type='button'; more.id='te-temp-more'; more.className='btn btn-sm btn-outline-light';
      more.addEventListener('click',()=>this.tempData?.more()); get('workdir-temp-list').after(more);
      const footer=document.createElement('div');footer.id='te-staging-footer';footer.className='te-staging-footer';
      footer.append(get('te-temp-selection'),get('te-temp-select'),get('te-temp-return'),toFolder,get('workdir-return-temp'),get('workdir-move-all-temp'));
      workspace.append(footer);
      get('workdir-return-temp').textContent='Return all';get('workdir-move-all-temp').textContent='Move all to new folder';
      get('workdir-return-temp').title='Return all staged image and caption pairs to their dataset folders';
      get('workdir-move-all-temp').title='Move all staged files into a new dataset folder';
      this.renderShelf();
      this.renderTemp();
      const selected=document.createElement('div'); selected.id='te-selected-tags'; selected.className='te-selected-tags'; selected.setAttribute('aria-label','Selected explorer tags');
      get('tagviz-cloud').before(selected);
      const only=document.createElement('label'); only.className='form-check-label te-selected-only';
      only.innerHTML='<input type="checkbox" class="form-check-input me-2" id="te-tags-selected-only">Selected Only';
      get('tagviz-filter').closest('.row').append(only);
      get('te-tags-selected-only').addEventListener('change',()=>{this.tagLimit=40;renderTags();});
      get('tagviz-filter').addEventListener('input',()=>{this.tagLimit=40;});
      get('tagviz-sync-status').classList.remove('d-none');
      selected.after(get('tagviz-sync'),get('tagviz-clear'),get('tagviz-sync-status'));
      get('tagviz-scan').textContent='Scan tags';
      get('tagviz-stats').closest('.col-md-2').classList.add('te-tag-stats-wrap');
      get('tagviz-stats').parentElement.before(get('tagviz-stats'));
      const preview=document.createElement('button'); preview.type='button'; preview.className='btn btn-outline-light'; preview.id='te-preview-batch'; preview.textContent='Preview Changes';
      preview.addEventListener('click',previewBatch); get('btn-run').before(preview);
      const scope=document.createElement('div'); scope.id='te-batch-scope'; scope.className='small';
      get('tags').before(scope);
      const reason=document.createElement('div'); reason.id='te-batch-reason'; reason.className='small text-muted'; reason.setAttribute('role','status'); get('btn-run').parentElement.after(reason);
      get('btn-run').setAttribute('aria-describedby','te-batch-reason te-batch-scope');
      get('tags').setAttribute('aria-describedby','mode-desc');
      const updateLabel=()=>{
        const mode=get('mode-select').value;
        document.querySelector('label[for="tags"]').textContent=({insert:'Tags to add',delete:'Tags to remove',replace:'Old tag → New tag mapping',dedup:'No tag input needed — clean duplicate tags'})[mode]||'Tags / mapping';
        document.querySelectorAll('.mode-btn').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.mode===mode)));
      };
      this.mode=updateLabel; get('mode-select').addEventListener('change',updateLabel); updateLabel();
      const exportNote=document.createElement('p'); exportNote.className='small text-muted mb-2';
      exportNote.id='te-export-summary';
      const warning=document.createElement('div'); warning.id='te-export-warning'; warning.className='small text-warning'; warning.setAttribute('role','status');
      exportPanel.querySelector('.dataset-export-head').after(exportNote); exportPanel.append(warning);
      const exportStatus=document.createElement('div'); exportStatus.id='te-export-status'; exportStatus.className='small'; exportStatus.setAttribute('role','status'); exportPanel.append(exportStatus);
      get('btn-dataset-zip').textContent='Export ZIP'; get('btn-dataset-zip').classList.remove('w-100');
      const refresh=get('workdir-refresh'); refresh.textContent='Rescan files';
      batch.classList.add('workspace-lock-target');
      ['workdir-move-all-temp','workdir-return-temp'].forEach(id => {
        const button = get(id);
        if (button) button.className = 'btn btn-sm btn-outline-light';
      });
      const result = document.createElement('div');
      result.id = 'te-file-result'; result.setAttribute('role','status');
      management.after(get('workdir-status'));
      get('workdir-status').after(result);
      const bind = (id, action) => get(id)?.addEventListener('click', action);
      bind('tagging-desktop-zoom-in', () => bridge.setImageZoom(bridge.getState().zoom + .2));
      bind('tagging-desktop-zoom-out', () => bridge.setImageZoom(bridge.getState().zoom - .2));
      bind('tagging-desktop-zoom-fit', bridge.resetImageZoom);
      bind('tagging-desktop-fullscreen', bridge.toggleImageFullscreen);

      const modal = get('tagging-quiz-modal');
      let returnFocus = null;
      modal.addEventListener('show.bs.modal', () => { returnFocus = document.activeElement; });
      modal.addEventListener('shown.bs.modal', () => {
        get('tagging-quiz-title')?.focus({preventScroll: true});
      });
      modal.addEventListener('hidden.bs.modal', () => {
        const candidates = [returnFocus, get('tagging-quiz-continue'), get('tagging-quiz-start')];
        const target = candidates.find(element => element?.matches?.('button,input,select,textarea,a') && element.checkVisibility() && !element.disabled);
        target?.focus({preventScroll:true});
      });
      window.addEventListener('bb:dataset-tag-editor-state', event => {
        get('tagging-desktop-zoom-value').textContent = `${Math.round((event.detail.zoom || 1) * 100)}%`;
      });
      const statusUpdate=()=>this.updateStatus();
      new MutationObserver(statusUpdate).observe(get('tagging-quiz-autosave'),{childList:true,subtree:true,characterData:true});
      new MutationObserver(statusUpdate).observe(get('tagging-caption-status'),{childList:true,subtree:true,characterData:true});
      this.updateContext();
      this.installed = true;
      this.refreshBatch?.();
    },

    project({root, dataset, ready, matches}) {
      if(this.projectRoot !== root) {this.tempSelected?.clear(); this.projectRoot=root; this.sourceTotal=null; this.exportImageCount=null; this.stagedCount=null; this.tempData=null; this.tempError=''; this.operationError='';this.renderShelf?.();if(get('te-staging-footer'))this.renderTemp();}
      this.projectReady=ready; this.projectMatches=matches;
      const path = get('te-project-path');
      if (path) {
        const name = get('te-project-name');
        if (name) name.textContent = root ? root.replace(/[\\/]+$/, '').split(/[\\/]/).pop() : 'Tag Editor';
        path.title = dataset || root || 'Choose a project';
        path.setAttribute('aria-label', `Working dataset: ${dataset || 'not selected'}`);
      }
      const status = get('te-project-state');
      if (status) {
        status.dataset.ready = String(ready);
        status.dataset.mismatch = String(!matches);
        this.updateStatus();
      }
      this.updateContext();
    },

    updateStatus() {
      const status=get('te-project-state'); if(!status)return;
      const caption=get('tagging-caption-status');
      const draft=get('tagging-quiz-autosave')?.textContent || '';
      const text=caption?.textContent || '';
      const active=!!get('tagging-quiz-image-name')?.textContent?.trim() && get('tagging-quiz-image-name')?.textContent !== '-';
      let state='ready', label='Editor Ready', hint='Project is ready for local editing.';
      if(status.dataset.setupLabel) {state=status.dataset.setupTone || 'warning';label=status.dataset.setupLabel;hint=status.dataset.setupHint || '';}
      else if(!this.projectMatches) {state='error';label='Session project mismatch';hint='Reopen a session belonging to this project.';}
      else if(!this.projectReady) {state='warning';label='Setup needed';hint='Choose and initialize a project.';}
      else if(this.operationBusy) {state='busy';label='Processing';hint='Updating local files and browser data. Wait before starting another operation.';}
      else if(this.operationError) {state='error';label='Operation Error';hint=this.operationError;}
      else if(active && /failed|error/i.test(draft+' '+text)) {state='error';label='Save Error';hint=draft+' · '+text;}
      else if(active && /saving|writing/i.test(draft+' '+text)) {state='busy';label='Saving';hint=draft+' · '+text;}
      else if(active && (caption?.dataset.state==='draft' || /pending/i.test(draft))) {state='warning';label='Unsaved Changes';hint='Session drafts and caption files are saved separately. '+text;}
      status.dataset.state=state; status.textContent=label; status.title=hint;
      this.publishRailProject();
    },

    busy(value) {
      this.operationBusy=value;
      get('tag-editor-layout')?.setAttribute('aria-busy',String(value));
      ['te-temp-return','te-temp-select','workdir-return-temp','te-flatten-dataset','gallery-send-selected-mobile','te-temp-to-folder','te-preview-batch','btn-run'].forEach(id=>{
        const button=get(id); if(!button)return;
        if(value){button.dataset.wasDisabled=String(button.disabled);button.disabled=true;}
        else button.disabled=button.dataset.wasDisabled==='true';
      });
      if(!value)this.renderTemp();
      this.refreshBatch?.();
      this.spinner(get('gallery-send-selected-mobile'),value);
      this.spinner(get('btn-run'),value);
      this.updateStatus();
    },

    moved(items) {
      items.forEach(item=>this.tempSelected?.delete(item.src.replace(/^_temp\//i,'')));
    },

    tempItems(data) {
      const increased=data.total>(this.stagedCount || 0);
      this.tempData=data; this.tempError=''; this.stagedCount=data.total;
      if(data.items.length===data.total){const available=new Set(data.items.map(item=>item.rel));this.tempSelected=new Set([...this.tempSelected].filter(rel=>available.has(rel)));}
      const folders=[...new Set(data.items.map(item=>item.rel.includes('/')?item.rel.slice(0,item.rel.lastIndexOf('/')):''))].sort();
      const selector=get('te-temp-folder'); const value=selector.value; selector.replaceChildren(new Option('All staged folders',''));
      folders.forEach(folder=>selector.add(new Option(folder || 'Staging root',folder || '.'))); selector.value=value;
      if(selector.selectedIndex<0)selector.value='';
      this.renderTemp();
      this.renderShelf?.();
      if(increased && !matchMedia('(prefers-reduced-motion: reduce)').matches) get('te-staging-shelf')?.animate?.([{boxShadow:'inset 0 0 0 1px var(--te-warning)'},{boxShadow:'inset 0 0 0 1px transparent'}],{duration:450});
      this.updateContext();
      get('workdir-temp-count').textContent=`${data.items.length} loaded / ${data.total} staged images`;
      get('te-temp-more').hidden=data.items.length>=data.total;
      get('te-temp-more').textContent=`Load more staged images (${data.items.length} / ${data.total})`;
    },

    tempFailed(message) {
      this.tempData=null;this.tempError=message||'Staging inventory unavailable';this.stagedCount=null;
      this.renderShelf?.();this.renderTemp();this.updateContext();
      const count=get('workdir-temp-count');if(count)count.textContent='Inventory unavailable';
    },

    renderTemp() {
      const data=this.tempData;
      const grid=get('workdir-temp-list');
      if(!grid)return;
      const known=!!data, populated=known&&data.total>0;
      get('te-temp-search').parentElement.hidden=!populated;
      get('te-staging-footer').hidden=!populated;
      get('te-temp-more').hidden=!populated||data.items.length>=data.total;
      grid.classList.toggle('te-staging-empty',!populated);
      if(!populated){
        this.tempVisible=[];grid.replaceChildren();
        const empty=document.createElement('div');empty.className='te-staging-empty-content';
        empty.innerHTML='<i class="bi bi-folder-symlink" aria-hidden="true"></i><strong></strong><span class="small text-muted"></span>';
        empty.querySelector('strong').textContent=this.tempError?'Could not load staging':known?'No staged images':'Checking staging…';
        empty.querySelector('span').textContent=this.tempError?'Rescan files to retry. '+this.tempError:known?'Drop dataset images here or use Stage selected. Paired captions move with them.':'Waiting for the staging inventory.';
        get('workdir-temp-count').textContent=this.tempError?'Inventory unavailable':known?'0 staged images':'Checking staging…';
        grid.append(empty);this.syncTempSelection();return;
      }
      const search=get('te-temp-search').value.trim().toLowerCase(); const folder=get('te-temp-folder').value;
      let items=data.items.filter(item=>(item.rel||'').toLowerCase().includes(search) && (!folder || (folder==='.'?!item.rel.includes('/'):item.rel.startsWith(folder+'/'))));
      const sort=get('te-temp-sort').value;
      items.sort((a,b)=>sort==='new' ? (b.created_ts||0)-(a.created_ts||0) : (sort==='za'?-1:1)*a.rel.localeCompare(b.rel,undefined,{numeric:true}));
      this.tempVisible=items;
      grid.replaceChildren();
      if(!items.length) {const empty=document.createElement('p'); empty.className='small text-muted'; empty.textContent=data.total?'No staged images match these filters.':'No staged images. Stage selected dataset images or drop them here.';grid.append(empty);}
      items.forEach(item=>{
        const card=document.createElement('article'); card.className='te-temp-card'+(this.tempSelected.has(item.rel)?' is-selected':''); card.draggable=true;
        const label=document.createElement('label');label.className='gallery-select';
        const check=document.createElement('input');check.type='checkbox';check.className='form-check-input';check.checked=this.tempSelected.has(item.rel);check.setAttribute('aria-label',`Select staged ${item.rel}`);
        const select=()=>{this.tempSelected.has(item.rel)?this.tempSelected.delete(item.rel):this.tempSelected.add(item.rel);this.syncTempSelection();};
        check.addEventListener('change',select);label.append(check);label.title='Select '+item.rel;
        card.addEventListener('click',event=>{if(!event.target.closest('button,label,input,details'))select();});
        const thumb=document.createElement('button');thumb.type='button';thumb.className='gallery-thumb';thumb.setAttribute('aria-label',`Preview staged ${item.rel}`);
        const image=document.createElement('img');image.loading='lazy';image.alt=item.name;image.src=`/api/tags/image?folder=${encodeURIComponent(data.root)}&area=temp&path=${encodeURIComponent(item.rel)}`;
        image.addEventListener('error',()=>{image.hidden=true;thumb.append(document.createTextNode('Preview unavailable'));});thumb.append(image);thumb.addEventListener('click',()=>data.preview(item.rel));
        const name=document.createElement('div');name.className='gallery-name';name.textContent=item.name;name.title=item.rel;
        const caption=document.createElement('div');caption.className='gallery-meta';caption.dataset.captionState=item.has_txt?(item.tag_count?'present':'empty'):'missing';caption.textContent=item.has_txt?(item.tag_count?item.tag_count+' tags':'Empty caption'):'Missing caption';
        const tags=document.createElement('div');tags.className='te-gallery-summary';const loaded=item.tags||[];tags.textContent=loaded.join(', ')||(item.has_txt?'Empty caption':'Missing caption');
        const remaining=Math.max(0,(item.tag_count||0)-loaded.length);if(remaining)tags.append(document.createTextNode(` · +${remaining} more; open preview for full caption.`));
        card.dataset.rel=item.rel;
        const info=document.createElement('details');info.className='te-caption-details';info.innerHTML='<summary title="Show loaded caption tags" aria-label="Show loaded caption tags"><i class="bi bi-info-circle" aria-hidden="true"></i></summary>';info.append(tags);
        card.append(label,thumb,name,caption,info);
        card.addEventListener('dragstart',event=>{
          const rels=(this.tempSelected.has(item.rel)?[...this.tempSelected]:[item.rel]).map(rel=>`_temp/${rel}`);
          event.dataTransfer.setData('application/x-bb-files',JSON.stringify(rels));event.dataTransfer.effectAllowed='move';
        });grid.append(card);
      });
      this.syncTempSelection();
    },

    syncTempSelection() {
      get('workdir-temp-list')?.querySelectorAll('.te-temp-card').forEach(card=>{
        const selected=this.tempSelected.has(card.dataset.rel);card.classList.toggle('is-selected',selected);card.querySelector('input').checked=selected;
      });
      const count=this.tempSelected.size;
      get('te-temp-selection').textContent=`${count} selected`;
      get('te-temp-return').textContent=count?`Return selected (${count})`:'Return selected';
      get('te-temp-to-folder').textContent=count?`Move selected (${count}) to folder`:'Move selected to folder';
      for(const id of ['te-temp-return','te-temp-to-folder'])get(id).hidden=!count;
      for(const id of ['workdir-return-temp','workdir-move-all-temp'])get(id).hidden=!!count;
      ['te-temp-return','te-temp-to-folder'].forEach(id=>{get(id).disabled=this.operationBusy || !this.tempData || !count;});
      const visible=this.tempVisible || [];
      get('te-temp-select').disabled=this.operationBusy || !visible.length;
      get('te-temp-select').textContent=visible.length && visible.every(item=>this.tempSelected.has(item.rel))?'Deselect visible':'Select visible';
      ['workdir-return-temp','workdir-move-all-temp'].forEach(id=>{get(id).disabled=this.operationBusy || !this.stagedCount;});
    },

    spinner(button,busy) {
      if(!button)return;button.classList.toggle('te-processing',!!busy);button.setAttribute('aria-busy',String(!!busy));
    },

    publishRailProject() {
      const status = get('te-project-state');
      window.bbPathContext?.setProjectSnapshot({
        root: this.projectRoot || '',
        ready: !!this.projectReady && !!this.projectMatches,
        total: this.sourceTotal,
        staged: this.stagedCount,
        state: status?.dataset.state,
        label: status?.textContent,
        hint: status?.title,
      });
    },

    updateContext() {
      this.publishRailProject();
      const total=this.sourceTotal;
      const count=Number.isFinite(total)?`${total} images${this.sourceLoaded<total?` · ${this.sourceLoaded} loaded`:''}`:'image count pending';
      const staged=Number.isFinite(this.stagedCount)?`${this.stagedCount} staged`:'staging count pending';
      if(get('te-project-path'))get('te-project-path').textContent=this.projectRoot?`Working: dataset/ · ${count} · ${staged}`:'Choose a project';
      if(get('te-export-summary'))get('te-export-summary').textContent=Number.isFinite(this.exportImageCount)?`${this.exportImageCount} matching images included · ${Number.isFinite(this.stagedCount)?this.stagedCount+' staged excluded':'staging count pending'}`:'Image counts available after loading the dataset.';
      if(get('te-export-warning'))get('te-export-warning').textContent=this.stagedCount?`${this.stagedCount} staged images excluded. Return staged files to include them. ZIP includes all other dataset files, including subfolders.`:'ZIP includes all dataset files except dataset/_temp/.';
    },

    batchState({state, captions=0, images=0, valid=false, mode=''}) {
      // Form persistence and project checks can emit changes before install
      // has created the composer controls. Keep writes disabled until then.
      const controls = ['te-batch-operations','te-batch-count','te-batch-scope','te-batch-reason','te-preview-batch','btn-run'];
      if (!this.installed || controls.some(id=>!get(id))) {
        for (const id of ['btn-run','te-preview-batch']) {
          const button = get(id);
          if (button) button.disabled = true;
        }
        return;
      }
      const known=state==='ready';
      get('te-batch-operations').classList.toggle('te-batch-empty',known && !images);
      const creates=known && !captions && images>0 && mode==='insert';
      const targets=creates?images:captions;
      const busy=this.operationBusy;
      get('te-batch-count').textContent=known?`${captions} staged captions`:state==='error'?'Scan failed':state==='loading'?'Scanning captions…':'Captions not scanned';
      get('te-batch-scope').textContent=`Target: ${known?`${captions} staged captions${creates?` · ${images} new captions after confirmation`:''}`:'scan required'} · dataset/_temp/`;
      get('te-batch-scope').title=get('te-project-path')?.title || '';
      const reason=!this.projectReady?'Choose a ready project.':!known?'Scan staged captions to check targets.':!images?'No staged images. Stage dataset images to begin.':!targets?'Staged images have no captions. Add Tags can create captions after confirmation.':!mode?'Choose a tag operation.':!valid?'Enter valid tags or a complete old->new mapping.':creates?'New caption files require confirmation.':'Preview is read-only. Apply updates staged captions only.';
      get('te-batch-reason').textContent=reason;
      ['btn-run','te-preview-batch'].forEach(id=>{get(id).disabled=busy || !this.projectReady || !known || !targets || !valid;});
      get('btn-run').textContent=creates?`Create ${images} captions`:`Apply to ${known?captions:0} captions`;
    },

    selectedTags(tags, remove) {
      const host=get('te-selected-tags'); if(!host)return;host.replaceChildren();
      const count=document.createElement('span');count.textContent=`${tags.size} selected`;host.append(count);
      tags.forEach(tag=>{const button=document.createElement('button');button.type='button';button.className='btn btn-sm btn-outline-info';button.textContent=tag+' ×';button.setAttribute('aria-label',`Remove selection ${tag}`);button.addEventListener('click',()=>remove(tag));host.append(button);});
    },

    segments({segments, entry, index, free, jump}) {
      const nav = get('tagging-desktop-segments');
      if (!nav) return;
      nav.hidden = free;
      const signature = JSON.stringify(segments.map(segment => [segment.id, segment.label, segment.short_label]));
      if (nav.dataset.signature !== signature) {
        nav.replaceChildren();
        segments.forEach((segment, i) => {
          const button = document.createElement('button');
          button.type = 'button';
          button.addEventListener('click', () => {
            if (button.dataset.locked !== 'true') jump(i + 1);
          });
          const number = document.createElement('span');
          number.className = 'te-step-number';
          number.setAttribute('aria-hidden', 'true');
          const label = document.createElement('span');
          label.className = 'te-step-label';
          label.textContent = segment.short_label || segment.label || segment.id;
          button.append(number, label);
          nav.append(button);
        });
        nav.dataset.signature = signature;
      }
      const {resolved,unlocked}=this.progress(segments,entry);
      Array.from(nav.children).forEach((button, i) => {
        const locked = i > unlocked;
        const complete = resolved[i] && !locked;
        const label = segments[i].label || segments[i].id;
        button.dataset.complete = String(complete);
        button.dataset.locked = String(locked);
        button.setAttribute('aria-disabled', String(locked));
        button.setAttribute('aria-label', `${i + 1}. ${label}, ${i === index ? 'current' : locked ? 'locked' : complete ? 'completed' : 'available'}`);
        button.dataset.quizTip = locked ? `${label}. Resolve earlier steps to unlock.` : label;
        button.toggleAttribute('data-quiz-help', locked);
        const marker = locked ? 'lock' : complete && i !== index ? 'check' : '';
        const number = button.firstElementChild;
        if (number.dataset.marker !== marker || !number.hasChildNodes()) {
          number.replaceChildren(marker ? window.BatchBenchGuidedTagging.icon(marker) : String(i + 1));
          number.dataset.marker = marker;
        }
        if (i === index) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
        button.title = `${segments[i].label}: ${locked ? 'resolve earlier steps first' : complete ? 'completed — revisit' : 'choose tags or Not Applicable'}`;
      });
    }
  };
})();
