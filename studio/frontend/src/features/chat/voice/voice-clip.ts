// Voice clips are told apart by id, not name: a user's own upload can be called voice.wav too.
const VOICE_CLIP_ID = "voice-";
const voiceClipFiles = new WeakSet<File>();

export function voiceClipFile(bytes: BlobPart, name = "voice.wav"): File {
  const file = new File([bytes], name, { type: "audio/wav" });
  voiceClipFiles.add(file);
  return file;
}

export function attachmentIdFor(file: File, id: string): string {
  return voiceClipFiles.has(file) ? `${VOICE_CLIP_ID}${id}` : id;
}

export function isVoiceClip(attachment: { id?: string }): boolean {
  return attachment.id?.startsWith(VOICE_CLIP_ID) ?? false;
}
