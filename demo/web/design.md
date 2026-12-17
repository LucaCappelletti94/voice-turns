# Controls

Luca chose a minimal page. It shows the messages on the page background, the voices as pills each with a remove button on its right, an Add voice icon button, a larger microphone icon button once a voice exists, and a help, a GitHub and a heart icon fixed to the top right corner of the window. Each pill takes the colour of its speaker's messages. Without voices Add voice is the only, larger button. Icon buttons carry their names as tooltips and accessible labels. A status line under the buttons shows the status, the recorded duration while capturing, the loading bar and any error. English transcription is always on.

| Control event | Loading | Idle | Starting or Recording | Stopping | Failed |
| --- | --- | --- | --- | --- | --- |
| Help icon | Open or close the help panel under the corner icons | Same | Same | Same | Same |
| GitHub or heart icon | Open the repository or the sponsor page in a new tab, or in the system browser inside the app | Same | Same | Same | Same |
| Add voice | Disabled | Open or close the voice form | Disabled | Disabled | Disabled |
| Voice form submitted with a name | Not applicable | Enroll microphone, keeping the form open with the sentence to read | Not applicable | Not applicable | Not applicable |
| Voice form canceled | Not applicable | Close the form and clear the name | Not applicable | Not applicable | Not applicable |
| A new voice name reported | Close the form and clear the name | Same | Same | Same | Same |
| Remove button on a voice pill | Disabled | Forget that voice | Disabled | Disabled | Disabled |
| Microphone button | Hidden without voices, else disabled and named Start microphone | Hidden without voices, else close the voice form, then Recognize microphone | Named Stop microphone, Stop | Disabled, named Stop microphone | Hidden without voices, else disabled and named Start microphone |
| Clear private data in the help panel | Clear private data | Same | Same | Same | Same |
| A listening session ends with messages | Not applicable | Pulse the heart three times | Not applicable | Not applicable | Not applicable |

The help panel explains the speaker labels, the grey words, the timings and the ten-minute limit, says that audio and voices stay on the device, and links the model credits.

# Capture states

| Event or job | Loading | Idle | Starting | Recording | Stopping | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| Speaker worker startup | Await model load with the worker name as request identifier | Ignore | Ignore | Ignore | Ignore | Restart on clear |
| Worker load progress | Show the stage under the status, restart the request's bound | Ignore | Same as Loading | Ignore | Ignore | Ignore |
| Load reply | Hide the bar | Ignore | Hide the bar | Ignore | Ignore | Ignore |
| English worker startup | Ignore | Ignore | Open on the first recognition, await its startup reply, then load English with the remembered encoder | Ignore | Ignore | Ignore |
| Enroll microphone | Reject | Resume device audio then request permission | Reject | Reject | Reject | Reject |
| Recognize microphone | Reject | Resume device audio, load English, then begin recognition | Reject | Reject | Reject | Reject |
| Forget a voice | Reject | Drop the name from the shown voices, then ask the speaker worker to drop the voice, failing as on any worker error | Reject | Reject | Reject | Reject |
| Recognition ready | Ignore | Ignore | Request microphone permission | Ignore | Ignore | Ignore |
| Microphone permission | Release late stream | Release late stream | Connect on grant or finish empty recognition and return to idle on denial | Ignore | Ignore | Release late stream |
| Device unavailable or permission timeout | Ignore | Ignore | Finish any open recognition, drain the English queue and return to idle | Ignore | Ignore | Ignore |
| Audio samples | Ignore | Ignore | Ignore | Convert device audio to 16 kHz and advance the recorded duration | Convert queued audio and flush the filter | Ignore |
| Microphone batch | Ignore | Ignore | Ignore | Enqueue for recognition, or retain for enrollment | Enqueue the tail or submit enrollment | Ignore |
| Recognition worker available | Ignore | Ignore | Ignore | Submit the oldest batch, asking for a draft when no later batch waits and the English worker has no segment or draft queued, in flight or kept, or wait for audio | Drain in order then finish | Ignore |
| Recognition worker busy | Ignore | Ignore | Await readiness | Continue capture and queue batches | Close microphone immediately and await analysis | Ignore |
| Queue overflow | Ignore | Ignore | Ignore | Close input and fail | Fail if audio was lost | Ignore |
| Stop | Ignore | Ignore | Cancel pending start and discard worker | Close input, drop the kept draft and drain, or finish enrollment | Ignore | Ignore |
| Capture limit | Ignore | Ignore | Ignore | Stop input and finish capture | Ignore | Ignore |
| Speaker worker reply | Ready with names | Ignore | Handle recognition readiness or cleanup | Append turns, queue English segments and keep the newest draft, or update names | Append turns and queue English segments, then await the English queue | Ignore |
| English worker available | Ignore | Ignore | Ignore | Submit the oldest segment, else the newest draft, or after a reply end the current microphone batch early, possibly empty, and wait | Submit the oldest segment, or clear the provisional words and idle once the finish reply arrived and the queue is empty | Ignore |
| English worker reply | Ignore | Ignore | Ignore | Append words or replace the provisional words in the span the draft's words cover, and remember a reported encoder | Same | Ignore |
| Finish | Ignore | Ignore | Ignore | Stop input then drain | Await finish reply and the English queue | Ignore |
| Invalid enrollment | Ignore | Ignore | Return to idle | Stop and return to idle | Return to idle | Ignore |
| Either worker errs, or neither replies nor reports progress within the bound | Fail and hide the bar | Fail | Stop input, fail and hide the bar | Stop input and fail | Stop input and fail | Ignore |
| Clear private data | Terminate and reload | Terminate and reload | Cancel, terminate and reload | Stop input, terminate and reload | Cancel, terminate and reload | Terminate and reload |

Both workers carry the page generation, and each has at most one outstanding request with an identifier and an inactivity bound that each progress report for that request restarts. A forget may still be outstanding when the next request goes out, since the speaker worker answers in arrival order. Reset aborts pending tasks, terminates both workers and reloads only the speaker worker. The device queue holds up to ten seconds. The recognition queue and the English queue hold up to ten minutes of 16 kHz audio, the session limit. Enrollment captures at most ten seconds. Stop during microphone enrollment submits at least two seconds or reports an error. Permission operations time out. Audio resources close on completion, cancellation, and failure.

Start the audio context in the click handler. Request the microphone only when the worker is ready. Permission denial keeps enrolled voices. Stop, reset and failure discard the device queue and filter after any drain.

## In the app

The Tauri app records and analyzes in Rust, so the page sends commands and shows what the app reports.

| Page event | Any phase |
| --- | --- |
| Page loads | Subscribe to the app's events and rebuild names, chat, phase and duration from the state it returns |
| Page becomes visible | Ask for the state and rebuild the same way |
| Start microphone or record a voice | Send the command with the remembered encoder, or the name |
| Stop | Send stop |
| Remove a voice | Send forget with the name |
| Clear private data | Send reset, then clear the chat |
| Phase, names or duration reported | Show them |
| Turns and words reported | Merge them into the chat |
| Provisional words reported | Replace the provisional words in the chat |
| Load progress reported | Show the stage under the status, or hide the bar when the load ends |
| Encoder reported | Remember it for this browser identity |
| Failure reported | Show it, as idle when recoverable, otherwise as failed |
| Command refused | Show the reason and keep the phase |

## Conversation

| Event | Empty | After the latest message, same speaker | After the latest message, another speaker | Before the end of the latest message |
| --- | --- | --- | --- | --- |
| Start microphone | Clear | Clear | Clear | Clear |
| Add a voice | Keep | Keep | Keep | Keep |
| Turn | Start message | Extend within 750 ms unless the message spans 20 seconds | Start message | Reopen and regroup |
| Word | Start message | Extend within 750 ms | Start message | Reopen and regroup |
| Provisional words | Remove the provisional words in the span the draft's words cover, then place each like a word | Same | Same | Same |
| Final words of a segment | Place them like words, then remove the provisional words before the segment's end | Same | Same | Same |
| No detections | Keep | Keep | Keep | Keep |
| Stop or finish | Process tail | Process tail | Process tail | Process tail |
| Error or cancellation | Keep | Keep | Keep | Keep |
| Clear private data | Clear | Clear | Clear | Clear |

Words arrive from the English worker after the turns they belong to, so they usually land inside messages built from turns. Reopening removes every message holding a segment that sorts after the earliest new one, then groups their segments with the new ones by the same rules. Merge turns and words by start time, taking turns first on ties and earlier arrivals first among equals. Use each word's own speaker label. Provisional words show greyed and sort after final words that start at the same time. A provisional word with a guessed speaker groups like a word of that speaker, and a message holding only provisional words shows its name greyed. Every new or changed message gets a fresh key. Show messages newest first and words in spoken order. Enrollment order fixes the avatar and side. Unmatched, ambiguous and overlapping speech stays unattributed.
