// KidsFace: the Kids Universe recognition package, built on face-api
const KidsFace = (() => {
  const MODELS = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model/";
  const gap = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  async function load() {
    await faceapi.nets.ssdMobilenetv1.loadFromUri(MODELS);
    await faceapi.nets.faceLandmark68Net.loadFromUri(MODELS);
    await faceapi.nets.faceRecognitionNet.loadFromUri(MODELS);
  }

  function detect(video) {
    const opts = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 });
    return faceapi.detectSingleFace(video, opts).withFaceLandmarks().withFaceDescriptor();
  }

  function eyesOpen(marks) {
    return [marks.getLeftEye(), marks.getRightEye()]
      .every(e => (gap(e[1], e[5]) + gap(e[2], e[4])) / (2 * gap(e[0], e[3])) > 0.18);
  }

  // returns the child's name, or null when not sure
  function match(face, kids) {
    const scores = kids.map(k => {
      const d = k.faces.map(f => faceapi.euclideanDistance(face.descriptor, f))
        .sort((x, y) => x - y).slice(0, 3);
      return { name: k.name, d: d.reduce((x, y) => x + y, 0) / d.length };
    }).sort((x, y) => x.d - y.d);
    const top = scores[0];
    const sure = top && top.d < 0.5 && (!scores[1] || scores[1].d - top.d > 0.05);
    return sure ? top.name : null;
  }

  return { load, detect, eyesOpen, match };
})();
