const test = require("node:test");
const assert = require("node:assert");
const { isAdLabel, rating, reviewCount } = require("../extension/parse.js");

test("rating", () => {
  assert.equal(rating("4.5 out of 5 stars"), 4.5);
  assert.equal(rating("4,5 von 5 Sternen"), 4.5);
  assert.equal(rating("5 out of 5"), 5);
  assert.equal(rating(""), 0);
  assert.equal(rating(null), 0);
});

test("ad label", () => {
  assert.ok(isAdLabel(" Sponsored\n"));
  assert.ok(isAdLabel("Gesponsert"));
  assert.ok(!isAdLabel("Officially sponsored team jersey"));
  assert.ok(!isAdLabel(null));
});

test("review count", () => {
  assert.equal(reviewCount("1,234"), 1234);
  assert.equal(reviewCount("(2.4K)"), 2400);
  assert.equal(reviewCount("(1.2M)"), 1200000);
  assert.equal(reviewCount("1.234"), 1234);
  assert.equal(reviewCount("1,00,000"), 100000);
  assert.equal(reviewCount("1 234"), 1234);
  assert.equal(reviewCount("1\u00a0234\u202f567"), 1234567);
  assert.equal(reviewCount("87 ratings"), 87);
  assert.equal(reviewCount("no reviews"), 0);
});
