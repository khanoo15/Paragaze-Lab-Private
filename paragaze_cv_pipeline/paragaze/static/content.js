// Task material. Replace/extend with longer texts for the real study (aim: ~8 min of reading).
const READING = [
 { title: "How sleep shapes memory",
   paras: [
    "During the day the brain records experiences quickly but loosely. Much of this early trace lives in the hippocampus, a structure that is good at capturing new episodes but poor at storing them for years. Sleep gives the brain a quiet period in which these traces can be replayed and gradually transferred to the cortex, where they are woven into existing knowledge.",
    "Researchers distinguish two broad kinds of sleep that contribute differently. Slow-wave sleep, dominant early in the night, is associated with the consolidation of facts and events. Rapid-eye-movement sleep, which becomes longer toward morning, is linked to emotional memories and to finding unexpected links between ideas. Cutting a night short therefore removes more of one kind than the other, depending on which end of the night is lost.",
    "Studies in which volunteers learned word pairs and were tested twelve hours later consistently find that those who slept in between remember more than those who stayed awake for the same period. The difference is not simply that waking life adds interference; even a short nap of about an hour can protect new material, which suggests an active process rather than passive shelter."],
   q: [ {after: 0, q: "Which brain structure holds early, loosely stored traces?", o: ["Cerebellum", "Hippocampus", "Brain stem"], a: 1},
        {after: 1, q: "Which sleep stage is linked to consolidating facts and events?", o: ["Slow-wave sleep", "REM sleep", "Light dozing"], a: 0},
        {after: 2, q: "What do the word-pair studies suggest about sleep?", o: ["It only reduces interference", "It is an active protective process", "It has no effect after 12 hours"], a: 1} ] },
 { title: "Why cities run hotter than the countryside",
   paras: [
    "On a calm summer night a city can be several degrees warmer than the farmland around it. This urban heat island effect has a few causes that add up. Dark roofs and asphalt absorb sunlight during the day and release it slowly after sunset, so the streets are still giving off heat when rural ground has already cooled.",
    "Vegetation matters too. Plants and moist soil cool the air by evaporating water, whereas sealed surfaces shed rain into drains almost at once. Tall buildings also trap heat between them and slow the wind that would otherwise carry it away, while air conditioners, vehicles and industry add heat directly.",
    "Planners have a toolbox of responses: lighter-coloured roofing, street trees, small parks and green roofs, and corridors that keep air moving. Trees are particularly effective because they provide shade and evaporative cooling together, but they need space for roots and regular watering during their first years."],
   q: [ {after: 0, q: "Why are city streets still warm after sunset?", o: ["Dark surfaces release stored heat slowly", "There is less sunlight", "Winds are stronger"], a: 0},
        {after: 1, q: "How do plants cool the surrounding air?", o: ["By reflecting light", "By evaporating water", "By blocking all wind"], a: 1},
        {after: 2, q: "Why are trees an especially effective response?", o: ["They give shade and evaporative cooling", "They need no care", "They replace roofs"], a: 0} ] }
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
