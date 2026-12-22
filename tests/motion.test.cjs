const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

test('瞬きを開き直す半目が、閉眼のタイマーで消えない', (t) => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const eyes = {hidden: true};
  vm.runInNewContext(fs.readFileSync(require.resolve('../web/motion.js'), 'utf8'), {
    document: {getElementById: id => id === 'eyes' ? eyes : {}},
    Image: class {},
    requestAnimationFrame() {},
    setTimeout, clearTimeout,
  });

  const advance = ms => {
    t.mock.timers.tick(ms);
    return eyes.hidden ? null : eyes.src;
  };
  assert.equal(advance(1600), '/assets/eyes-half-band.png');
  assert.equal(advance(70), '/assets/eyes-closed-band.png');
  assert.equal(advance(100), '/assets/eyes-half-band.png');
  assert.equal(advance(70), null);
});
