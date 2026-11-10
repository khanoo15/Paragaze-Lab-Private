// Task material.
const READING = [
  {
    title: "How bees share where the food is",
    paras: [
      "Honey bees live together in a hive. When a bee finds flowers with lots of food, it flies back to tell the others.",
      "The bee tells them by dancing. It moves in a figure-eight shape on the wall of the hive.",
      "The angle of the dance shows which way to fly. A longer dance means the flowers are farther away.",
      "Other bees watch the dance and then fly straight to the flowers. This helps the whole hive find food quickly."
    ],
    q: [
      { after: 0, q: "Where do honey bees live?",
        o: ["In a hive", "In the ground", "In a river"], a: 0 },
      { after: 1, q: "How does a bee tell the others about food?",
        o: ["By buzzing loudly", "By dancing", "By leaving a smell trail"], a: 1 },
      { after: 2, q: "What does a longer dance mean?",
        o: ["The food is closer", "The flowers are farther away", "The bee is tired"], a: 1 },
      { after: 3, q: "What do the other bees do after watching the dance?",
        o: ["Fly straight to the flowers", "Stay in the hive", "Start their own dance"], a: 0 }
    ]
  },
  {
    title: "How rainbows form",
    paras: [
      "A rainbow appears when sunlight shines through raindrops. You usually see one when the sun is behind you and rain is in front of you.",
      "Sunlight looks white, but it is really made of many colors. When light enters a raindrop, it bends and splits into these colors.",
      "The light then bounces off the back of the drop and bends again as it leaves. Each color comes out at a slightly different angle.",
      "Red appears on the outer edge of the rainbow and violet on the inner edge. Together, the colors make a curved band in the sky."
    ],
    q: [
      { after: 0, q: "What do you need to see a rainbow?",
        o: ["Snow and wind", "Sunlight and raindrops", "Clouds and fog"], a: 1 },
      { after: 1, q: "What happens to sunlight inside a raindrop?",
        o: ["It splits into many colors", "It turns black", "It disappears"], a: 0 },
      { after: 2, q: "Why do the colors separate?",
        o: ["They are different sizes", "Each color leaves at a slightly different angle", "The wind pushes them apart"], a: 1 },
      { after: 3, q: "Which color is on the outer edge of a rainbow?",
        o: ["Violet", "Blue", "Red"], a: 2 }
    ]
  }
];
const SUMMARY_PROMPT = "In 2-3 sentences, summarise the main idea of the second article.";

// Planning task: build a one-day itinerary under constraints.
const PLAN = {
  start: "09:00", budget: 180, hours: 9,
  acts: [
    {id: "museum", name: "History museum", cost: 25, h: 2, tags: ["culture", "indoor"]},
    {id: "gallery", name: "Art gallery", cost: 30, h: 1.5, tags: ["culture", "indoor"]},
    {id: "park", name: "Botanical garden", cost: 10, h: 2, tags: ["outdoor", "nature"]},
    {id: "hike", name: "Hill walk", cost: 0, h: 3, tags: ["outdoor", "nature"]},
    {id: "market", name: "Night market", cost: 15, h: 2, tags: ["food", "crowd"]},
    {id: "lunch", name: "Local restaurant", cost: 40, h: 1.5, tags: ["food"]},
    {id: "cafe", name: "Riverside cafe", cost: 18, h: 1, tags: ["food"]},
    {id: "boat", name: "Harbour boat tour", cost: 45, h: 2, tags: ["outdoor"]},
    {id: "theme", name: "Theme park", cost: 70, h: 4, tags: ["crowd"]},
    {id: "tower", name: "Observation tower", cost: 28, h: 1, tags: ["view"]}
  ],
  rules: [
    {id: "budget", text: "Total cost at most 180", test: s => s.cost <= 180},
    {id: "time", text: "Total time at most 9 hours", test: s => s.h <= 9},
    {id: "food", text: "Include at least one food stop", test: s => s.sel.some(a => a.tags.includes("food"))},
    {id: "outdoor", text: "At most two outdoor activities", test: s => s.sel.filter(a => a.tags.includes("outdoor")).length <= 2},
    {id: "culture", text: "Include at least one culture activity (Ali's preference)", test: s => s.sel.some(a => a.tags.includes("culture"))},
    {id: "crowd", text: "No crowded places (Sara dislikes crowds)", test: s => !s.sel.some(a => a.tags.includes("crowd"))},
    {id: "min", text: "Plan at least 4 activities", test: s => s.sel.length >= 4}
  ]
};
