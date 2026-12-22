// Pure text parsing for Amazon result cards, kept apart from the DOM code so it can be tested.
const SRRParse = {
  // An element whose whole text is the ad label. Matching anywhere in the card
  // would miss joined text ("SponsoredPhone case") and flag titles that contain the word.
  isAdLabel(text) {
    return /^(sponsored|gesponsert|प्रायोजित)$/i.test(String(text || "").trim());
  },

  // "4.5 out of 5 stars", "4,5 von 5 Sternen" -> 4.5
  rating(text) {
    const match = String(text || "").match(/(\d(?:[.,]\d)?)/);
    const value = match ? parseFloat(match[1].replace(",", ".")) : 0;
    return value >= 1 && value <= 5 ? value : 0;
  },

  // "1,234", "(2.4K)", "1.234", "12,345 ratings", "1,00,000", "1 234" -> number of reviews
  reviewCount(text) {
    const match = String(text || "").match(/(\d[\d.,]*(?:\s\d{3}(?!\d))*)\s*([km])?(?![a-z])/i);
    if (!match) return 0;
    if (match[2]) {
      const scale = match[2].toLowerCase() === "k" ? 1e3 : 1e6;
      return Math.round(parseFloat(match[1].replace(",", ".")) * scale);
    }
    return parseInt(match[1].replace(/[.,\s]/g, ""), 10);
  },
};

if (typeof module !== "undefined") module.exports = SRRParse;
