// Encoding a picture for the model: drawn to a canvas (that applies the photo's orientation, reads what the server does
// not take: HEIC, WebP, TIFF, the first frame of a GIF) and scaled down to the server's largest area. Shared by the chat
// page and the capture panel (each page has this file put in).

const IMG_MAX_PIXELS = 1572864;     // the server's largest area (ImageLimits::default().max_pixels)
const IMG_MAX_BYTES = 16 << 20;     // one image file (vision::MAX_IMAGE_BYTES)
const IMG_MAX_RATIO = 200;          // the server refuses a side more than 200 times the other
const IMG_JPEG_QUALITY = 0.92;
// the size an image is drawn at: the same shape, within the server's largest area, never larger than it is
function fitSize(w, h) {
  if (w * h <= IMG_MAX_PIXELS) return [w, h];
  const k = Math.sqrt(IMG_MAX_PIXELS / (w * h));
  return [Math.max(1, Math.floor(w * k)), Math.max(1, Math.floor(h * k))];
}
const isPng = (f) => f.type === 'image/png' || (!f.type && /\.png$/i.test(f.name || ''));
const dataBytes = (b64) => Math.floor(b64.length * 3 / 4);
async function loadPicture(file) {
  try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch (_) { /* decode it as an <img> */ }
  const url = await new Promise((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => no(r.error);
    r.readAsDataURL(file);
  });
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}
function drawn(pic, w, h, opaque) {
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  if (opaque) { g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); } // JPEG has no transparency
  g.imageSmoothingQuality = 'high';
  g.drawImage(pic, 0, 0, w, h);
  return cv;
}
function splitDataUrl(url) {
  const m = /^data:([^;,]+);base64,(.*)$/.exec(url);
  return m ? { mime: m[1], data: m[2] } : null;
}
// PNG stays PNG (screenshots), everything else becomes JPEG
async function encodeImage(file) {
  const pic = await loadPicture(file);
  const sw = pic.naturalWidth || pic.width, sh = pic.naturalHeight || pic.height;
  if (!sw || !sh) throw new Error('empty');
  if (Math.max(sw, sh) / Math.min(sw, sh) > IMG_MAX_RATIO) throw new Error('shape');
  const [w, h] = fitSize(sw, sh);
  let out = isPng(file) ? splitDataUrl(drawn(pic, w, h, false).toDataURL('image/png')) : null;
  if (!out || dataBytes(out.data) > IMG_MAX_BYTES) out = splitDataUrl(drawn(pic, w, h, true).toDataURL('image/jpeg', IMG_JPEG_QUALITY));
  if (pic.close) pic.close();
  if (!out || (out.mime !== 'image/png' && out.mime !== 'image/jpeg') || dataBytes(out.data) > IMG_MAX_BYTES) throw new Error('encode');
  return { mime: out.mime, data: out.data, w, h };
}
