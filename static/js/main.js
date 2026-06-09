/* ============================================================
   © 2026 AreneSha AI Labs
   Multimodal AI Inference Studio - JS Logic
   ============================================================ */

document.addEventListener('DOMContentLoaded', () => {
  
  // ==========================================
  // 1. SECTION NAVIGATION & ANIMATIONS
  // ==========================================
  const navLinks = document.querySelectorAll('.sidebar-link');
  const sections = document.querySelectorAll('.app-section');
  const sidebar = document.getElementById('sidebar');
  const mobileMenuBtn = document.getElementById('mobile-menu-btn');
  const pageTitle = document.getElementById('current-page-title');

  function switchSection(targetId) {
    let targetTitle = "Dashboard";
    
    navLinks.forEach(link => {
      link.classList.remove('active');
      if (link.dataset.target === targetId) {
        link.classList.add('active');
        targetTitle = link.innerText.trim();
      }
    });

    pageTitle.innerText = targetTitle;

    sections.forEach(section => {
      if (section.id === targetId) {
        section.classList.remove('hidden');
        gsap.fromTo(section, 
          { opacity: 0, y: 15 }, 
          { opacity: 1, y: 0, duration: 0.4, ease: 'power2.out' }
        );
      } else {
        section.classList.add('hidden');
      }
    });

    if (window.innerWidth <= 768 && sidebar) {
      sidebar.classList.remove('open');
    }
  }
  window.switchSection = switchSection;

  navLinks.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      switchSection(link.dataset.target);
    });
  });

  if (mobileMenuBtn) {
    mobileMenuBtn.addEventListener('click', () => {
      sidebar.classList.toggle('open');
    });
  }

  switchSection('dashboard');
  

  // ==========================================
  // 2. YOLO OBJECT DETECTION (Webcam & Static)
  // ==========================================
  const yoloStartBtn = document.getElementById('yolo-start-btn');
  const yoloStopBtn = document.getElementById('yolo-stop-btn');
  const yoloImageBtn = document.getElementById('yolo-image-btn');
  const yoloImgSpinner = document.getElementById('yolo-img-spinner');
  
  const videoFeed = document.getElementById('video-feed');
  const yoloPlaceholder = document.getElementById('yolo-placeholder');
  const yoloSpinner = document.getElementById('yolo-spinner');
  const yoloModelInput = document.getElementById('yolo-model');
  const yoloImageInput = document.getElementById('yolo-image');

  if (yoloStartBtn) {
    yoloStartBtn.addEventListener('click', async () => {
      if (!yoloModelInput.files.length) {
          alert('You MUST upload a pretrained YOLO .pt model first!');
          return;
      }
      
      yoloStartBtn.disabled = true;
      yoloSpinner.classList.remove('hidden');
      yoloPlaceholder.classList.add('hidden');
      
      try {
        const formData = new FormData();
        formData.append('model', yoloModelInput.files[0]);
        
        const res = await fetch('/start_webcam', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to start webcam');
        
        videoFeed.src = '/video_feed?' + new Date().getTime(); // Prevent caching
        videoFeed.classList.remove('hidden');
        
        yoloStartBtn.classList.add('hidden');
        yoloStopBtn.classList.remove('hidden');
      } catch (err) {
        console.error(err);
        yoloPlaceholder.innerText = err.message;
        yoloPlaceholder.classList.remove('hidden');
      } finally {
        yoloStartBtn.disabled = false;
        yoloSpinner.classList.add('hidden');
      }
    });
  }

  if (yoloStopBtn) {
    yoloStopBtn.addEventListener('click', async () => {
      yoloStopBtn.disabled = true;
      try {
        await fetch('/stop_webcam', { method: 'POST' });
        videoFeed.src = "";
        videoFeed.classList.add('hidden');
        yoloPlaceholder.innerText = "Camera is offline";
        yoloPlaceholder.classList.remove('hidden');
        
        yoloStopBtn.classList.add('hidden');
        yoloStartBtn.classList.remove('hidden');
      } catch (err) {
        console.error(err);
      } finally {
        yoloStopBtn.disabled = false;
      }
    });
  }
  
  if (yoloImageBtn) {
    yoloImageBtn.addEventListener('click', async () => {
      if (!yoloModelInput.files.length) {
          alert('You MUST upload a pretrained YOLO .pt model first!');
          return;
      }
      if (!yoloImageInput.files.length) {
          alert('Please select an image to detect.');
          return;
      }
      
      yoloImageBtn.disabled = true;
      yoloImgSpinner.classList.remove('hidden');
      videoFeed.classList.add('hidden');
      yoloPlaceholder.innerText = "Running static inference...";
      yoloPlaceholder.classList.remove('hidden');
      
      try {
        const formData = new FormData();
        formData.append('model', yoloModelInput.files[0]);
        formData.append('image', yoloImageInput.files[0]);
        
        const res = await fetch('/run_yolo_inference', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Inference failed');
        
        videoFeed.src = data.image_url + '?t=' + Date.now();
        videoFeed.classList.remove('hidden');
        yoloPlaceholder.classList.add('hidden');
        
      } catch (err) {
        console.error(err);
        yoloPlaceholder.innerText = err.message;
        yoloPlaceholder.classList.remove('hidden');
      } finally {
        yoloImageBtn.disabled = false;
        yoloImgSpinner.classList.add('hidden');
      }
    });
  }


  // ==========================================
  // 3. VISION AI (Multi-Model)
  // ==========================================
  const visionForm = document.getElementById('vision-form');
  const visionResultImg = document.getElementById('vision-result-img');
  const visionPlaceholder = document.getElementById('vision-placeholder');
  const visionCaptionOutput = document.getElementById('vision-caption-output');
  const visionBtn = document.getElementById('vision-btn');
  const visionBtnText = document.getElementById('vision-btn-text');
  const visionBtnSpinner = document.getElementById('vision-btn-spinner');
  const visionCancelBtn = document.getElementById('vision-cancel-btn');
  
  let visionAbortController = null;
  
  if (visionForm) {
    visionForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      
      const visionModelUpload = document.getElementById('vision-model-upload');
      if (!visionModelUpload || !visionModelUpload.files.length) {
          alert('You MUST upload a training dataset (.zip) for the Vision Engine!');
          return;
      }
      
      visionAbortController = new AbortController();
      const formData = new FormData(visionForm);
      
      visionBtn.disabled = true;
      visionBtnText.textContent = 'Analyzing...';
      visionBtnSpinner.classList.remove('hidden');
      visionCancelBtn.classList.remove('hidden');
      visionCancelBtn.classList.add('flex');
      
      visionCaptionOutput.innerText = "Running Vision Inference...";

      try {
        const res = await fetch('/run_vision_inference', {
          method: 'POST',
          body: formData,
          signal: visionAbortController.signal
        });
        
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Inference failed');
        
        visionPlaceholder.classList.add('hidden');
        visionResultImg.src = data.image_url + '?t=' + Date.now();
        visionResultImg.classList.remove('hidden');
        
        visionCaptionOutput.innerHTML = `<span class="text-white">${data.caption}</span>`;
        
        gsap.fromTo(visionResultImg, 
          { opacity: 0, scale: 0.98 }, 
          { opacity: 1, scale: 1, duration: 0.5, ease: 'power2.out' }
        );
        
      } catch (err) {
        if (err.name === 'AbortError') {
            visionCaptionOutput.innerHTML = `<span class="text-yellow-400">Inference Cancelled</span>`;
        } else {
            console.error(err);
            visionCaptionOutput.innerHTML = `<span class="text-red-400">Error: ${err.message}</span>`;
        }
      } finally {
        visionBtn.disabled = false;
        visionBtnText.textContent = 'Analyze';
        visionBtnSpinner.classList.add('hidden');
        visionCancelBtn.classList.add('hidden');
        visionCancelBtn.classList.remove('flex');
        visionAbortController = null;
      }
    });
    
    visionCancelBtn.addEventListener('click', () => {
        if (visionAbortController) {
            visionAbortController.abort();
        }
    });
  }


  // ==========================================
  // 4. SPEECH AI (Whisper)
  // ==========================================
  const whisperForm = document.getElementById('whisper-form');
  const whisperBtn = document.getElementById('whisper-btn');
  const whisperBtnSpinner = document.getElementById('whisper-btn-spinner');
  const whisperCancelBtn = document.getElementById('whisper-cancel-btn');
  const transcriptBox = document.getElementById('transcript-box');
  
  let whisperAbortController = null;
  
  if (whisperForm) {
    whisperForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      
      const whisperModelUpload = document.getElementById('whisper-model-upload');
      if (!whisperModelUpload || !whisperModelUpload.files.length) {
          alert('You MUST upload an Audio Dataset (.zip) for the Whisper Engine!');
          return;
      }
      
      whisperAbortController = new AbortController();
      const formData = new FormData(whisperForm);
      
      whisperBtn.disabled = true;
      whisperBtnSpinner.classList.remove('hidden');
      whisperCancelBtn.classList.remove('hidden');
      whisperCancelBtn.classList.add('flex');
      
      transcriptBox.innerHTML = '<div class="flex items-center text-primary"><div class="spinner mr-3"></div> Transcribing audio...</div>';
      
      try {
        const res = await fetch('/run_whisper_inference', {
          method: 'POST',
          body: formData,
          signal: whisperAbortController.signal
        });
        
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Inference failed');
        
        let html = '';
        if (data.segments && data.segments.length > 0) {
            data.segments.forEach(seg => {
                html += `<span class="text-white font-bold">[${seg.start.toFixed(2)}s --> ${seg.end.toFixed(2)}s]</span> ${seg.text}<br><br>`;
            });
        } else {
            html = `<span class="text-white">${data.text}</span>`;
        }
        
        transcriptBox.innerHTML = html;
        gsap.from(transcriptBox, { opacity: 0, y: 10, duration: 0.5 });
        
      } catch (err) {
        if (err.name === 'AbortError') {
            transcriptBox.innerHTML = `<span class="text-yellow-400">Inference Cancelled</span>`;
        } else {
            console.error(err);
            transcriptBox.innerHTML = `<span class="text-red-400">Error: ${err.message}</span>`;
        }
      } finally {
        whisperBtn.disabled = false;
        whisperBtnSpinner.classList.add('hidden');
        whisperCancelBtn.classList.add('hidden');
        whisperCancelBtn.classList.remove('flex');
        whisperAbortController = null;
      }
    });
    
    whisperCancelBtn.addEventListener('click', () => {
        if (whisperAbortController) {
            whisperAbortController.abort();
        }
    });
  }

  // ==========================================
  // 5. LLM AI (TinyLLaMA Chat)
  // ==========================================
  const chatForm = document.getElementById('chat-form');
  const chatInput = document.getElementById('chat-input');
  const chatHistory = document.getElementById('chat-history');
  const llmModelUpload = document.getElementById('llm-model-upload');
  const llmCancelBtn = document.getElementById('llm-cancel-btn');
  
  let llmAbortController = null;

  function addChatBubble(text, sender) {
    const div = document.createElement('div');
    div.className = 'flex gap-4 items-start mb-4 opacity-0 transform translate-y-4';
    
    if (sender === 'user') {
      div.innerHTML = `
        <div class="chat-bubble user shadow-[0_0_15px_rgba(0,240,255,0.05)] border-primary/20 ml-auto order-1">
          ${text}
        </div>
        <div class="w-8 h-8 rounded-full bg-primary/20 border border-primary/30 flex-shrink-0 flex items-center justify-center text-primary order-2">
          <i class="fas fa-user text-xs"></i>
        </div>
      `;
    } else {
      div.innerHTML = `
        <div class="w-8 h-8 rounded-full bg-purple-500/20 border border-purple-500/30 flex-shrink-0 flex items-center justify-center text-purple-400">
          <i class="fas fa-robot text-xs"></i>
        </div>
        <div class="chat-bubble ai shadow-[0_0_15px_rgba(168,85,247,0.05)] border-purple-500/20 whitespace-pre-wrap">
          ${text}
        </div>
      `;
    }
    
    chatHistory.appendChild(div);
    chatHistory.scrollTop = chatHistory.scrollHeight;
    
    gsap.to(div, { opacity: 1, y: 0, duration: 0.3, ease: 'power2.out' });
    return div;
  }

  if (chatForm) {
    chatForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const message = chatInput.value.trim();
      if (!message) return;
      
      llmAbortController = new AbortController();
      
      addChatBubble(message, 'user');
      chatInput.value = '';
      chatInput.disabled = true;
      
      llmCancelBtn.classList.remove('hidden');
      llmCancelBtn.classList.add('flex');
      
      const typingDiv = document.createElement('div');
      typingDiv.className = 'flex gap-4 items-start mb-4';
      typingDiv.innerHTML = `
        <div class="w-8 h-8 rounded-full bg-purple-500/20 border border-purple-500/30 flex-shrink-0 flex items-center justify-center text-purple-400">
          <i class="fas fa-robot text-xs"></i>
        </div>
        <div class="chat-bubble ai bg-transparent border-none shadow-none flex items-center gap-1 py-3">
          <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
        </div>
      `;
      chatHistory.appendChild(typingDiv);
      chatHistory.scrollTop = chatHistory.scrollHeight;

      // API Call
      try {
        const formData = new FormData();
        formData.append('prompt', message);
        if (llmModelUpload && llmModelUpload.files.length > 0) {
            formData.append('model', llmModelUpload.files[0]);
        }
        
        const res = await fetch('/run_llm_inference', {
          method: 'POST',
          body: formData,
          signal: llmAbortController.signal
        });
        
        const data = await res.json();
        typingDiv.remove();
        
        if (!res.ok) throw new Error(data.error || 'Inference failed');
        addChatBubble(data.response, 'ai');
        
      } catch (err) {
        typingDiv.remove();
        if (err.name === 'AbortError') {
            addChatBubble('Inference Cancelled', 'ai');
        } else {
            console.error(err);
            addChatBubble(`Error: ${err.message}`, 'ai');
        }
      } finally {
        chatInput.disabled = false;
        chatInput.focus();
        llmCancelBtn.classList.add('hidden');
        llmCancelBtn.classList.remove('flex');
        llmAbortController = null;
      }
    });
    
    llmCancelBtn.addEventListener('click', () => {
        if (llmAbortController) {
            llmAbortController.abort();
        }
    });
  }


  // ==========================================
  // 6. MOCK SYSTEM TELEMETRY
  // ==========================================
  setInterval(() => {
    const cpuBar = document.getElementById('bar-cpu');
    const cpuStat = document.getElementById('stat-cpu');
    const gpuBar = document.getElementById('bar-gpu');
    const gpuStat = document.getElementById('stat-gpu');
    const ramBar = document.getElementById('bar-ram');
    const ramStat = document.getElementById('stat-ram');
    
    if(cpuBar) {
      const cpuVal = Math.floor(Math.random() * 25) + 15;
      cpuBar.style.width = cpuVal + '%';
      cpuStat.innerText = cpuVal + '%';
      
      if(gpuBar) {
          const gpuVal = Math.floor(Math.random() * 40) + 20;
          gpuBar.style.width = gpuVal + '%';
          gpuStat.innerText = gpuVal + '%';
      }
      
      const ramVal = (4.0 + (Math.random() * 0.4)).toFixed(1);
      ramBar.style.width = ((ramVal / 16) * 100) + '%';
      ramStat.innerText = ramVal + ' GB';
    }
  }, 2000);

});
