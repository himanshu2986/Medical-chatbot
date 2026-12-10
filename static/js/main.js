$(document).ready(function () {
  const chatMessages = $("#chat-messages");
  const userInput = $("#user-input");
  const autocompleteList = $("#autocomplete-list");
  const typingIndicator = $("#typing-indicator");
  const dockChips = $("#dock-chips");
  const followupContainer = $("#followup-chips-container");
  const micBtn = $("#mic-btn");

  let currentDiagnosisData = null;
  let isRecording = false;
  let recognition = null;

  // Initialize Speech Recognition if supported
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = 'en-US';

    recognition.onstart = function () {
      isRecording = true;
      micBtn.addClass('recording');
      userInput.attr('placeholder', 'Listening... Speak your symptoms now');
    };

    recognition.onresult = function (event) {
      const transcript = event.results[0][0].transcript;
      userInput.val(transcript);
      sendMessage(transcript);
    };

    recognition.onerror = function (event) {
      console.warn('Speech recognition error:', event.error);
      stopRecording();
    };

    recognition.onend = function () {
      stopRecording();
    };
  } else {
    micBtn.attr('title', 'Voice input not supported in this browser').css('opacity', '0.5');
  }

  function startRecording() {
    if (recognition) {
      try { recognition.start(); } catch (e) { console.warn(e); }
    }
  }

  function stopRecording() {
    isRecording = false;
    micBtn.removeClass('recording');
    userInput.attr('placeholder', "Type symptoms (e.g. 'high fever', 'chest pain') or click suggestions above...");
  }

  micBtn.on('click', function () {
    if (!recognition) {
      alert("Speech recognition is not supported in your current browser.");
      return;
    }
    if (isRecording) {
      recognition.stop();
    } else {
      startRecording();
    }
  });

  // Scroll chat
  function scrollToBottom() {
    chatMessages.stop().animate({ scrollTop: chatMessages[0].scrollHeight }, 280);
  }

  // Escape HTML
  function escapeHtml(text) {
    const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
    return String(text).replace(/[&<>"']/g, function(m) { return map[m]; });
  }

  // Render User Bubble
  function appendUserMessage(text) {
    const html = `
      <div class="message-row user">
        <div class="msg-avatar user"><i class="fa-solid fa-user"></i></div>
        <div class="msg-bubble-wrap">
          <div class="msg-bubble">${escapeHtml(text)}</div>
          <div class="msg-meta" style="justify-content:flex-end;"><span>You</span></div>
        </div>
      </div>
    `;
    typingIndicator.before(html);
    scrollToBottom();
  }

  // Render Bot Bubble
  function appendBotMessage(htmlContent, rawTextToSpeak) {
    const speakPayload = rawTextToSpeak ? escapeHtml(rawTextToSpeak) : '';
    const html = `
      <div class="message-row bot">
        <div class="msg-avatar bot"><i class="fa-solid fa-staff-snake"></i></div>
        <div class="msg-bubble-wrap">
          <div class="msg-bubble">${htmlContent}</div>
          <div class="msg-meta">
            <span>Meddy Assistant</span>
            <button class="speak-btn" onclick="speakText(this, '${speakPayload}')">
              <i class="fa-solid fa-volume-high"></i> Read
            </button>
          </div>
        </div>
      </div>
    `;
    typingIndicator.before(html);
    scrollToBottom();
  }

  // Update Active Symptoms Dock
  function updateDock(activeSymptoms, ruledOut) {
    dockChips.empty();
    const hasActive = activeSymptoms && activeSymptoms.length > 0;
    const hasRuledOut = ruledOut && ruledOut.length > 0;

    if (!hasActive && !hasRuledOut) {
      dockChips.append('<span class="dock-empty-msg">No symptoms logged yet. Mention symptoms naturally below, choose quick suggestions, or browse body systems.</span>');
      return;
    }

    if (hasActive) {
      activeSymptoms.forEach(function (sym) {
        const pill = $(`
          <span class="dock-pill">
            <i class="fa-solid fa-check" style="font-size:0.7rem; color:var(--accent-teal);"></i> ${escapeHtml(sym.label)}
            <span class="dock-pill-remove" onclick="removeSymptom('${sym.id}')" title="Remove">&times;</span>
          </span>
        `);
        dockChips.append(pill);
      });
    }

    if (hasRuledOut) {
      ruledOut.forEach(function (sym) {
        const pill = $(`
          <span class="dock-pill" style="background:rgba(43,20,31,0.85); border-color:rgba(244,63,94,0.35); color:var(--accent-rose);">
            <i class="fa-solid fa-xmark" style="font-size:0.7rem;"></i> Ruled out: ${escapeHtml(sym.label)}
          </span>
        `);
        dockChips.append(pill);
      });
    }
  }

  // Update Dynamic Follow-up Suggestions
  function updateFollowups(followups) {
    if (!followupContainer) return;
    followupContainer.empty();
    if (!followups || followups.length === 0) {
      followups = [
        { id: "high_fever", label: "High Fever" },
        { id: "headache", label: "Headache" },
        { id: "cough", label: "Cough" },
        { id: "joint_pain", label: "Joint Pain" }
      ];
    }

    followups.slice(0, 5).forEach(function (f) {
      const chip = $(`<span class="followup-chip" onclick="sendPrompt('${f.id.replace(/_/g, ' ')}')">+ ${escapeHtml(f.label)}</span>`);
      followupContainer.append(chip);
    });
  }

  // Render Differential Diagnosis Card
  function renderDiagnosisCard(data) {
    currentDiagnosisData = data;
    const primary = data.primary_disease;
    const topList = data.top_diagnoses || [];
    const confBadge = data.confidence_level || 'Evaluated Differential';

    // Differential Bars (Transparent Clinical Match Scores, Not Pseudo-Percentages)
    let barsHtml = '';
    const colors = ['var(--accent-emerald)', 'var(--accent-cyan)', 'var(--accent-purple)'];
    topList.forEach(function (item, idx) {
      const barColor = colors[idx] || 'var(--accent-blue)';
      const matchedStr = (item.matched_symptoms || []).join(', ');
      barsHtml += `
        <div class="prob-item" style="margin-bottom:0.85rem; padding-bottom:0.6rem; border-bottom:1px solid #1e293b;">
          <div class="prob-labels">
            <span><b>${idx + 1}. ${escapeHtml(item.disease)}</b> <span style="font-size:0.75rem; color:#94a3b8; font-weight:normal;">(${escapeHtml(item.tier || '')})</span></span>
            <span style="color:${barColor}; font-family:'JetBrains Mono', monospace; font-size:0.82rem;">Symptom Match Score: <b>${item.match_score}%</b></span>
          </div>
          <div class="prob-track" style="margin-top:0.35rem;">
            <div class="prob-fill" style="width:${item.match_score}%; background:${barColor};"></div>
          </div>
          <div class="match-metric-row">
            <span class="match-metric-chip"><i class="fa-solid fa-user-check" style="color:var(--accent-cyan);"></i> Patient Coverage: <b>${escapeHtml(item.coverage_detail || '')}</b></span>
            <span class="match-metric-chip"><i class="fa-solid fa-book-medical" style="color:var(--accent-purple);"></i> ${escapeHtml(item.profile_match || '')}</span>
          </div>
          <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.25rem;">
            Matches reported signs: <i>${escapeHtml(matchedStr || 'General symptom constellation')}</i>
          </div>
        </div>
      `;
    });

    // Spaced symptom badges (Fixes the ChillsHigh fever display bug)
    let symsTags = '';
    (data.logged_symptoms || []).forEach(function (s) {
      symsTags += `<span class="sym-badge"><i class="fa-solid fa-check" style="font-size:0.7rem; color:var(--accent-emerald);"></i> ${escapeHtml(s.label)}</span>`;
    });
    (data.ruled_out_symptoms || []).forEach(function (s) {
      symsTags += `<span class="sym-badge negative"><i class="fa-solid fa-xmark" style="font-size:0.7rem; color:var(--accent-rose);"></i> Ruled out: ${escapeHtml(s.label)}</span>`;
    });

    // Precautions
    let precHtml = '';
    (data.precautions || []).forEach(function (p) {
      precHtml += `<li><i class="fa-solid fa-circle-check"></i> ${escapeHtml(p)}</li>`;
    });

    // Multi-Factor Clinical Triage Card
    let sevHtml = '';
    if (data.severity && data.severity.triage_level !== 'None') {
      const s = data.severity;
      const bClass = s.badge_class || (s.is_emergency ? 'badge-emergency' : (s.is_severe ? 'badge-elevated' : 'badge-moderate'));
      const icon = s.is_emergency ? 'fa-triangle-exclamation' : (s.is_severe ? 'fa-shield-halved' : 'fa-circle-info');
      sevHtml = `
        <div class="severity-card ${bClass}">
          <div class="sev-header">
            <span class="sev-tag ${bClass}"><i class="fa-solid ${icon}"></i> ${escapeHtml(s.triage_level)}</span>
            <span class="sev-score">Estimated Urgency: <b>${s.score}/${s.max_scale}</b></span>
          </div>
          <div class="sev-body">
            <p><b>Clinical Assessment:</b> ${escapeHtml(s.rationale)}</p>
            ${s.triage_limitation ? `<p style="margin-top:0.35rem; font-size:0.76rem; color:#94a3b8; font-style:italic;"><b>ℹ️ Triage Methodology Note:</b> ${escapeHtml(s.triage_limitation)}</p>` : ''}
            ${s.escalation_criteria && s.escalation_criteria !== 'None' ? `<p style="margin-top:0.4rem; font-size:0.8rem; color:#fde68a;"><b>⚠️ Emergency Warning Signs (Red Flags):</b> ${escapeHtml(s.escalation_criteria)}</p>` : ''}
            ${s.suggested_workup && s.suggested_workup !== 'None' ? `<p style="margin-top:0.3rem; font-size:0.8rem; color:#93c5fd;"><b>🧪 Potential Diagnostic Considerations:</b> ${escapeHtml(s.suggested_workup)}</p>` : ''}
          </div>
        </div>
      `;
    }

    const cardHtml = `
      <div class="diagnosis-card">
        <div class="diag-badge-bar">
          <div class="diag-primary-tag">
            <i class="fa-solid fa-stethoscope"></i> Most Consistent Pattern: ${escapeHtml(primary)}
          </div>
          <span class="diag-conf-badge">
            ${escapeHtml(confBadge)}
          </span>
        </div>

        <div class="prob-breakdown">
          <div class="prob-title"><i class="fa-solid fa-chart-simple"></i> Differential Conditions Under Consideration</div>
          <div style="font-size:0.75rem; color:#94a3b8; margin-top:-0.2rem; margin-bottom:0.65rem;">
            Ranked by <b>Symptom Match Score</b> (Evaluated against dataset presentation profiles; does not represent absolute clinical probability).
          </div>
          ${barsHtml}
        </div>

        <div class="diag-section-title"><i class="fa-solid fa-clipboard-check"></i> Evaluated Patient Symptoms (${(data.logged_symptoms||[]).length})</div>
        <div class="sym-badge-container">${symsTags || '<span style="color:#94a3b8; font-size:0.85rem;">None specified</span>'}</div>

        <div class="diag-section-title"><i class="fa-solid fa-circle-info"></i> Clinical Overview</div>
        <div class="diag-desc-box">${escapeHtml(data.description)}</div>

        <div class="diag-section-title"><i class="fa-solid fa-shield-heart"></i> Recommended Supportive Precautions</div>
        <ul class="prec-list">${precHtml}</ul>

        ${sevHtml}

        <div class="diag-card-actions">
          <button class="btn-diag-action" onclick="openReportModal()">
            <i class="fa-solid fa-file-pdf"></i> Export Doctor Report
          </button>
          <button class="btn-diag-action" onclick="speakDiagnosis()">
            <i class="fa-solid fa-volume-high"></i> Read Diagnosis
          </button>
        </div>
      </div>
    `;

    const speechSummary = `Differential analysis: Most consistent condition is ${primary}. Precautions include: ${(data.precautions||[]).join(', ')}`;
    appendBotMessage(cardHtml, speechSummary);
  }

  // Send message to server
  function sendMessage(text, forceEval = false) {
    if (!text || text.trim() === '') return;

    if (!forceEval) {
      appendUserMessage(text);
    }
    autocompleteList.hide();
    userInput.val('');

    typingIndicator.css('display', 'flex');
    scrollToBottom();

    $.ajax({
      url: "/symptom",
      type: "POST",
      contentType: "application/json;charset=utf-8",
      data: JSON.stringify({ sentence: text, force: forceEval }),
      dataType: "json",
      success: function (res) {
        typingIndicator.hide();

        if (typeof res === 'string') {
          appendBotMessage(res, res.replace(/<[^>]*>?/gm, ''));
          return;
        }

        if (res.type === 'diagnosis') {
          renderDiagnosisCard(res);
          updateDock([], []);
          updateFollowups([]);
        } else if (res.type === 'followup_required') {
          // CLINICAL FOLLOW-UP INQUIRY GATE WITH YES / NO / NOT SURE
          let questionsHtml = '';
          (res.follow_up_questions || []).forEach(function (q) {
            questionsHtml += `
              <div class="followup-question-item">
                <div class="followup-q-text"><i class="fa-solid fa-stethoscope" style="color:var(--accent-cyan); font-size:0.8rem;"></i> ${escapeHtml(q.question)}</div>
                <div class="followup-q-disc">${escapeHtml(q.discriminator)}</div>
                <div class="followup-q-actions">
                  <button type="button" class="btn-q-yes" onclick="answerFollowup(this, '${escapeHtml(q.symptom_id)}', 'yes')">
                    <i class="fa-solid fa-check"></i> Yes
                  </button>
                  <button type="button" class="btn-q-no" onclick="answerFollowup(this, '${escapeHtml(q.symptom_id)}', 'no')">
                    <i class="fa-solid fa-xmark"></i> No
                  </button>
                  <button type="button" class="btn-q-unsure" onclick="answerFollowup(this, '${escapeHtml(q.symptom_id)}', 'unsure')">
                    <i class="fa-solid fa-question"></i> Not Sure
                  </button>
                </div>
              </div>
            `;
          });

          const boxHtml = `
            <div class="followup-box">
              <div class="followup-box-title">
                <i class="fa-solid fa-circle-question"></i> Clinical Differential Clarification Needed
              </div>
              <div>${res.message}</div>
              <div style="margin-top:0.75rem;">
                <b style="font-size:0.82rem; color:#cbd5e1;">Targeted Clinical Follow-ups:</b>
                ${questionsHtml}
              </div>
              <button class="btn-force-diag" onclick="forceDiagnosis()">
                <i class="fa-solid fa-arrow-right"></i> Proceed with Preliminary 1-Symptom Screening Anyway
              </button>
            </div>
          `;
          appendBotMessage(boxHtml, "Clinical clarification required before generating a reliable differential diagnosis.");
          updateDock(res.active_symptoms, res.ruled_out || []);
        } else if (res.type === 'symptom_acknowledged') {
          const added = res.added_symptoms.map(s => `<b>${escapeHtml(s.label)}</b>`).join(', ');
          const total = res.active_symptoms.map(s => `<b>${escapeHtml(s.label)}</b>`).join(', ');

          let emergencyNotice = '';
          if (res.emergency_alert) {
            emergencyNotice = `
              <div style="margin-top:0.6rem; padding:0.6rem 0.8rem; background:rgba(239,68,68,0.18); border-left:3px solid #ef4444; border-radius:6px; color:#fca5a5; font-size:0.82rem;">
                <b>🚨 Alert:</b> ${escapeHtml(res.emergency_alert.rationale)}
              </div>
            `;
          }

          let followupsInquiry = '';
          if (res.follow_up_questions && res.follow_up_questions.length > 0) {
            const firstQ = res.follow_up_questions[0];
            followupsInquiry = `
              <div class="followup-question-item" style="margin-top:0.65rem;">
                <div class="followup-q-text"><b>💡 Clinical Follow-up:</b> ${escapeHtml(firstQ.question)}</div>
                <div class="followup-q-disc">${escapeHtml(firstQ.discriminator)}</div>
                <div class="followup-q-actions">
                  <button type="button" class="btn-q-yes" onclick="answerFollowup(this, '${escapeHtml(firstQ.symptom_id)}', 'yes')">
                    <i class="fa-solid fa-check"></i> Yes
                  </button>
                  <button type="button" class="btn-q-no" onclick="answerFollowup(this, '${escapeHtml(firstQ.symptom_id)}', 'no')">
                    <i class="fa-solid fa-xmark"></i> No
                  </button>
                  <button type="button" class="btn-q-unsure" onclick="answerFollowup(this, '${escapeHtml(firstQ.symptom_id)}', 'unsure')">
                    <i class="fa-solid fa-question"></i> Not Sure
                  </button>
                </div>
              </div>
            `;
          }

          const html = `
            I noted ${added}.<br>
            <span style="color:#64748b; font-size:0.85rem;">Currently recorded: ${total}</span><br>
            ${emergencyNotice}
            ${followupsInquiry}
            <div style="margin-top:0.4rem; font-size:0.82rem; color:#94a3b8;">
              Mention other symptoms, click the suggestions, or click <b>'Done / Run Diagnosis'</b>!
            </div>
          `;
          appendBotMessage(html, `I noted ${res.added_symptoms.map(s => s.label).join(', ')}`);
          updateDock(res.active_symptoms, res.ruled_out || []);
          updateFollowups(res.follow_ups);
        } else if (res.type === 'unrecognized') {
          appendBotMessage(res.message, "I couldn't identify a specific symptom from that description.");
          updateDock(res.active_symptoms, res.ruled_out || []);
          updateFollowups(res.follow_ups);
        } else if (res.type === 'info') {
          appendBotMessage(res.message, res.message);
        }
      },
      error: function () {
        typingIndicator.hide();
        appendBotMessage("<span style='color:#ef4444;'>⚠️ Server error connecting to Meddy Pro diagnosis engine.</span>");
      }
    });
  }

  // Answer follow-up question with Yes, No, or Not Sure
  window.answerFollowup = function (btnElement, symId, choice) {
    const card = $(btnElement).closest('.followup-question-item');
    const label = symId.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());

    if (choice === 'yes') {
      card.html(`
        <div style="color:var(--accent-cyan); font-size:0.82rem; font-weight:600;">
          <i class="fa-solid fa-circle-check"></i> Confirmed: <b>${escapeHtml(label)}</b>
        </div>
      `);
      sendMessage(symId.replace(/_/g, ' '));
    } else if (choice === 'no') {
      card.html(`
        <div style="color:#f43f5e; font-size:0.82rem; font-weight:600;">
          <i class="fa-solid fa-circle-xmark"></i> Ruled out: <b>${escapeHtml(label)}</b> (Absent)
        </div>
      `);
      $.ajax({
        url: "/symptom/rule_out",
        type: "POST",
        contentType: "application/json;charset=utf-8",
        data: JSON.stringify({ symptom_id: symId }),
        dataType: "json",
        success: function (res) {
          updateDock(res.active_symptoms, res.ruled_out || []);
          updateFollowups(res.follow_ups);
        }
      });
    } else if (choice === 'unsure') {
      card.fadeOut(200, function () { $(this).remove(); });
    }
  };

  // Force diagnosis override
  window.forceDiagnosis = function () {
    appendUserMessage("Proceed with preliminary screening");
    sendMessage('done', true);
  };

  // Remove symptom handler
  window.removeSymptom = function (symId) {
    $.ajax({
      url: "/symptoms/remove",
      type: "POST",
      contentType: "application/json;charset=utf-8",
      data: JSON.stringify({ symptom_id: symId }),
      dataType: "json",
      success: function (res) {
        updateDock(res.active_symptoms, []);
        updateFollowups(res.follow_ups);
        appendBotMessage(
          `Removed <b>${escapeHtml(symId.replace(/_/g, ' '))}</b> from your consultation.`,
          `Removed ${symId.replace(/_/g, ' ')}`
        );
      }
    });
  };

  // Form submit
  window.handleUserSubmit = function (e) {
    if (e) e.preventDefault();
    sendMessage(userInput.val().trim());
  };

  // Shortcut for chips
  window.sendPrompt = function (text) {
    sendMessage(text);
  };

  // Autocomplete logic
  userInput.on('input', function () {
    const val = $(this).val().toLowerCase().trim();
    autocompleteList.empty();

    if (val.length >= 2 && Array.isArray(allSymptoms)) {
      const matches = allSymptoms.filter(function (sym) {
        return sym.toLowerCase().includes(val);
      }).slice(0, 8);

      if (matches.length > 0) {
        matches.forEach(function (match) {
          const item = $(`
            <div class="autocomplete-item">
              <span>${escapeHtml(match)}</span>
              <span style="font-size:0.75rem; color:#64748b;">Click to select</span>
            </div>
          `);
          item.on('click', function () {
            userInput.val(match);
            autocompleteList.hide();
            userInput.focus();
          });
          autocompleteList.append(item);
        });
        autocompleteList.show();
      } else {
        autocompleteList.hide();
      }
    } else {
      autocompleteList.hide();
    }
  });

  $(document).on('click', function (e) {
    if (!$(e.target).closest('.chat-input-wrapper').length) {
      autocompleteList.hide();
    }
  });

  // Reset conversation
  window.resetConsultation = function () {
    $.ajax({
      url: "/reset",
      type: "POST",
      success: function () {
        chatMessages.find('.message-row:not(#typing-indicator)').remove();
        updateDock([], []);
        updateFollowups([]);
        appendBotMessage(
          "Consultation cleared! Please describe what symptoms you're currently feeling, or browse using the <b>Body Systems Explorer</b>."
        );
      }
    });
  };

  // Text to Speech
  window.speakText = function (btn, text) {
    if (!window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    if (!text) {
      const bubble = $(btn).closest('.msg-bubble-wrap').find('.msg-bubble');
      text = bubble.text();
    }
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.0;
    utter.pitch = 1.0;
    window.speechSynthesis.speak(utter);
  };

  window.speakMessage = function (btn) {
    window.speakText(btn);
  };

  window.speakDiagnosis = function () {
    if (!currentDiagnosisData || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const text = `Most consistent condition: ${currentDiagnosisData.primary_disease}. Recommended precautions: ${(currentDiagnosisData.precautions||[]).join(', ')}.`;
    const utter = new SpeechSynthesisUtterance(text);
    window.speechSynthesis.speak(utter);
  };

  // Symptom Explorer Modal
  window.openSymptomExplorer = function () {
    $("#explorer-modal").css('display', 'flex');
  };

  window.closeSymptomExplorer = function () {
    $("#explorer-modal").hide();
  };

  window.selectExplorerSymptom = function (sym) {
    closeSymptomExplorer();
    sendMessage(sym.replace(/_/g, ' '));
  };

  // Doctor Report Modal
  window.openReportModal = function () {
    if (!currentDiagnosisData) return;
    const d = currentDiagnosisData;
    const dateStr = new Date().toLocaleString();

    let symList = (d.logged_symptoms || []).map(s => `<li><b>${escapeHtml(s.label)}</b> (Confirmed Present)</li>`).join('');
    let ruledOutList = (d.ruled_out_symptoms || []).map(s => `<li style="color:#b91c1c;"><i>${escapeHtml(s.label)}</i> (Reported Absent / Ruled Out)</li>`).join('');
    let topList = (d.top_diagnoses || []).map(item => `<li><b>${escapeHtml(item.disease)}</b> — <b>Symptom Match Score: ${item.match_score}%</b> (${escapeHtml(item.tier || '')})<br><span style="font-size:0.82rem; color:#475569;">• ${escapeHtml(item.coverage_detail || '')} | ${escapeHtml(item.profile_match || '')}</span></li>`).join('');
    let precList = (d.precautions || []).map(p => `<li>${escapeHtml(p)}</li>`).join('');

    let triageHtml = 'None';
    if (d.severity) {
      const s = d.severity;
      triageHtml = `
        <b>${escapeHtml(s.triage_level)}</b> (Estimated Urgency: ${s.score}/${s.max_scale})<br>
        <p style="margin:0.25rem 0; color:#334155;"><b>Assessment:</b> ${escapeHtml(s.rationale)}</p>
        ${s.triage_limitation ? `<p style="margin:0.25rem 0; font-size:0.8rem; color:#64748b;"><i>Note: ${escapeHtml(s.triage_limitation)}</i></p>` : ''}
        ${s.escalation_criteria && s.escalation_criteria !== 'None' ? `<p style="margin:0.25rem 0; font-size:0.82rem; color:#b45309;"><b>Red-Flag Escalation Criteria:</b> ${escapeHtml(s.escalation_criteria)}</p>` : ''}
        ${s.suggested_workup && s.suggested_workup !== 'None' ? `<p style="margin:0.25rem 0; font-size:0.82rem; color:#0369a1;"><b>Diagnostic Considerations:</b> ${escapeHtml(s.suggested_workup)}</p>` : ''}
      `;
    }

    const html = `
      <div class="report-header">
        <div>
          <h2 style="margin:0; font-family:'Outfit', sans-serif; color:#0369a1;">PROVISIONAL CLINICAL DECISION-SUPPORT SUMMARY</h2>
          <div style="font-size:0.82rem; color:#dc2626; font-weight:700; margin-top:2px;">STATUS: NON-DEFINITIVE DECISION SUPPORT — NOT A CONFIRMED DIAGNOSIS</div>
          <div style="font-size:0.8rem; color:#64748b; margin-top:2px;">Consultation Timestamp: ${dateStr}</div>
        </div>
        <div class="report-badge">ALGORITHMIC DECISION SUPPORT</div>
      </div>

      <div style="margin-bottom:1rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#0f172a;">1. PATIENT SYMPTOM RECORD:</h4>
        <div style="font-size:0.82rem; color:#475569; margin-bottom:0.35rem;">Distinguishes confirmed reported symptoms from negative signs ruled out during clinical questioning:</div>
        <ul style="margin:0; padding-left:1.25rem;">
          ${symList || '<li>No positive symptoms recorded</li>'}
          ${ruledOutList}
        </ul>
      </div>

      <div style="margin-bottom:1rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#0f172a;">2. DIFFERENTIAL CONDITIONS UNDER CONSIDERATION:</h4>
        <div style="margin:0 0 0.4rem 0; font-size:0.8rem; color:#64748b;">
          Ranked by <b>Symptom Match Score</b> based on patient symptom coverage, dataset profile Jaccard similarity, and soft-voting ensemble likelihood. These do not represent absolute medical probabilities.
        </div>
        <ul style="margin:0; padding-left:1.25rem; line-height:1.6;">${topList}</ul>
      </div>

      <div style="margin-bottom:1rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#0f172a;">3. CLINICAL TRIAGE & RED-FLAG MONITORING:</h4>
        <div style="margin:0; font-size:0.86rem; background:#f8fafc; padding:0.65rem 0.85rem; border-radius:6px; border:1px solid #e2e8f0;">
          ${triageHtml}
        </div>
      </div>

      <div style="margin-bottom:1rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#0f172a;">4. CLINICAL OVERVIEW (MOST CONSISTENT CONDITION):</h4>
        <p style="margin:0; font-size:0.88rem; background:#f8fafc; padding:0.65rem; border-left:3px solid #0284c7;">
          ${escapeHtml(d.description)}
        </p>
      </div>

      <div style="margin-bottom:1.25rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#0f172a;">5. SUPPORTIVE PRECAUTIONS (EVIDENCE-BASED GUIDANCE):</h4>
        <ul style="margin:0; padding-left:1.25rem;">${precList}</ul>
      </div>

      <div style="font-size:0.76rem; color:#64748b; border-top:1px solid #e2e8f0; padding-top:0.75rem; line-height:1.45;">
        <b>Formal Academic & Clinical Safeguard:</b> This summary is produced by Meddy Pro for algorithmic decision-support and educational demonstration. It is not an automated medical diagnostic tool. All clinical investigations and treatments must be guided by a certified physician upon comprehensive physical examination and vital sign evaluation.
      </div>
    `;

    $("#report-sheet-content").html(html);
    $("#report-modal").css('display', 'flex');
  };

  window.closeReportModal = function () {
    $("#report-modal").hide();
  };

  window.printReport = function () {
    window.print();
  };

  window.copyReportText = function () {
    if (!currentDiagnosisData) return;
    const d = currentDiagnosisData;
    const text = `
PROVISIONAL CLINICAL DECISION-SUPPORT SUMMARY (NOT A CONFIRMED DIAGNOSIS)
Date: ${new Date().toLocaleString()}

1. CONFIRMED PATIENT SYMPTOMS:
${(d.logged_symptoms||[]).map(s => ' - ' + s.label).join('\n')}
${(d.ruled_out_symptoms||[]).length ? '\nRULED-OUT (NEGATIVE) SIGNS:\n' + d.ruled_out_symptoms.map(s => ' - ' + s.label + ' (Absent)').join('\n') : ''}

2. DIFFERENTIAL CONDITIONS UNDER CONSIDERATION (SYMPTOM MATCH SCORES):
${(d.top_diagnoses||[]).map(t => ` - ${t.disease}: Symptom Match Score ${t.match_score}% (${t.tier}) [${t.coverage_detail}]`).join('\n')}

3. CLINICAL TRIAGE & RED-FLAGS:
${d.severity ? `${d.severity.triage_level} (Estimated Urgency: ${d.severity.score}/${d.severity.max_scale})\nAssessment: ${d.severity.rationale}\nWarning Signs: ${d.severity.escalation_criteria}` : 'N/A'}

4. OVERVIEW:
${d.description}

5. SUPPORTIVE PRECAUTIONS:
${(d.precautions||[]).map(p => ' - ' + p).join('\n')}

Notice: Computer-aided decision support only. Consult a licensed physician for professional medical diagnosis.
    `.trim();

    navigator.clipboard.writeText(text).then(function () {
      alert("Consultation summary copied to clipboard!");
    });
  };
});
