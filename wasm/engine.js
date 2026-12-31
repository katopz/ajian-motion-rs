// The page's and the test's way into the engine: text in, text out.
async function openEngine(bytes) {
  const { module, instance } = await WebAssembly.instantiate(bytes, {});
  let { exports } = instance;
  return ask => {
    const text = new TextEncoder().encode(JSON.stringify(ask));
    try {
      const at = exports.request(text.length);
      if (!at) return { refusal: 'That recipe is too long.' };
      new Uint8Array(exports.memory.buffer, at, text.length).set(text);
      const good = exports.make();
      const answer = new TextDecoder().decode(new Uint8Array(exports.memory.buffer, exports.answer(), exports.answer_len()));
      return good ? { clip: answer } : { refusal: answer };
    } catch (error) { // a trap leaves the memory in any state: start afresh
      exports = new WebAssembly.Instance(module, {}).exports;
      return { refusal: `The engine stopped: ${error.message}` };
    }
  };
}
