// Task material. Replace/extend with longer texts for the real study (aim: ~7 min of reading).
const READING = [
 { title: "How sleep shapes memory",
   paras: [
    "During the day, the brain records new experiences quickly in the hippocampus. Sleep gives the brain a quiet window to replay these traces and transfer them to the cortex for long-term storage.",
    "Slow-wave sleep dominates the early part of the night and helps consolidate facts and events. Cutting early sleep short mainly impairs factual recall.",
    "Rapid-eye-movement (REM) sleep becomes longer toward morning. It supports emotional memory processing and helps form creative connections between ideas.",
    "In word-pair experiments, volunteers who slept between learning and testing remembered significantly more than those who stayed awake for the same twelve-hour period.",
    "Even a one-hour daytime nap can protect newly learned material from being forgotten, showing that sleep actively strengthens memory rather than merely blocking distractions."],
   q: [ {after: 0, q: "Which brain structure initially holds new daily experiences?", o: ["Cerebellum", "Hippocampus", "Brain stem"], a: 1},
        {after: 1, q: "Which sleep stage is linked to consolidating facts and events?", o: ["Slow-wave sleep", "REM sleep", "Light dozing"], a: 0},
        {after: 2, q: "When does REM sleep become longest during the night?", o: ["Right at bedtime", "Toward morning", "Only during naps"], a: 1},
        {after: 3, q: "What did the twelve-hour word-pair studies show?", o: ["Sleepers remembered more than awake participants", "Awake participants performed better", "Sleep made no difference"], a: 0},
        {after: 4, q: "What does the effect of a one-hour nap suggest about sleep?", o: ["It only reduces interference", "It actively strengthens memory", "It erases old memories"], a: 1} ] },
 { title: "Why cities run hotter than the countryside",
   paras: [
    "On calm summer nights, cities can be several degrees warmer than nearby rural areas—a phenomenon known as the urban heat island effect.",
    "Dark roofs and asphalt absorb sunlight all day and release that stored heat slowly after sunset, keeping city streets warm long into the night.",
    "Rural plants and moist soil cool the air naturally by evaporating water, whereas paved city surfaces quickly channel rainwater into underground drains.",
    "Tall buildings trap warm air in narrow street canyons and block cooling winds, while cars, factories, and air conditioners pump extra waste heat into the air.",
    "Planners counter urban heat using reflective roofs, green spaces, and street trees, which cool neighborhoods through both shade and water evaporation."],
   q: [ {after: 0, q: "What is the extra warmth of cities compared to rural areas called?", o: ["Greenhouse inversion", "Urban heat island effect", "Thermal smog"], a: 1},
        {after: 1, q: "Why do city streets stay warm after sunset?", o: ["Dark surfaces release stored heat slowly", "There is less cloud cover", "Winds speed up at night"], a: 0},
        {after: 2, q: "How do plants and moist soil cool the surrounding air?", o: ["By reflecting sound", "By evaporating water", "By blocking all wind"], a: 1},
        {after: 3, q: "How do tall buildings contribute to city heat?", o: ["They trap warm air and block wind", "They absorb rainwater", "They cool the pavement"], a: 0},
        {after: 4, q: "Why are street trees especially effective at cooling cities?", o: ["They provide both shade and evaporative cooling", "They require no water", "They replace asphalt roads"], a: 0} ] }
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
