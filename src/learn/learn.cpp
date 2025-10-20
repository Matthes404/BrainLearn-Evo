#include "learn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <vector>

#include "../misc.h"
#include "../uci.h"
#include "../wdl/win_probability.h"

using namespace std;
using namespace Brainlearn;

LearningData LD;

namespace {

constexpr uint32_t ExperienceMagic      = 0x32454C42u;  // 'BLE2'
constexpr uint16_t ExperienceVersion    = 2u;
constexpr double   ConfidenceScale      = 65535.0;
constexpr double   DepthNormalizer      = 16.0;
constexpr double   SampleNormalizer     = std::log1p(64.0);
constexpr double   NoveltyAgeNormalizer = 60.0 * 60.0 * 12.0;  // 12 hours
constexpr uint16_t MinConfidenceNew     = 9000;
constexpr uint16_t MinConfidenceExisting = 6000;
constexpr Brainlearn::Depth MinDepthNewEntry      = 6;
constexpr Brainlearn::Depth MinDepthExistingEntry = 4;
constexpr std::uint16_t     MinStabilityNewEntry  = 35;
constexpr std::uint16_t     MinStabilityExisting  = 25;
constexpr Brainlearn::Depth SelDepthSlack         = 4;
constexpr Brainlearn::Depth DepthRegressionAllowance = 2;
constexpr Brainlearn::Value MaxNonMateScoreMagnitude = 1500;
constexpr Brainlearn::Value MaxScoreJumpForUpdate     = 600;
constexpr std::uint16_t     SmallSampleSmoothingThreshold = 4;
constexpr bool              EnableLearningSkipLogging      = false;

struct LegacyLearningMove {
    Brainlearn::Depth depth;
    Brainlearn::Value score;
    Brainlearn::Move  move;
    int               performance;
};

struct LegacyPersistedLearningMove {
    Brainlearn::Key   key;
    LegacyLearningMove learningMove;
};

static_assert(sizeof(LegacyPersistedLearningMove) == 24, "Legacy entry size mismatch");

LearningMode identify_learning_mode(const string& lm) {
    if (lm == "Off")
        return LearningMode::Off;

    if (lm == "Standard")
        return LearningMode::Standard;

    return LearningMode::Self;
}

double clamp01(double value) {
    return std::max(0.0, std::min(1.0, value));
}

std::uint16_t clamp_fraction_to_u16(double value) {
    return static_cast<std::uint16_t>(std::lround(clamp01(value) * ConfidenceScale));
}

std::uint32_t current_wallclock_seconds() {
    return static_cast<std::uint32_t>(std::time(nullptr));
}

bool is_forced_mate(Value v) {
    return is_decisive(v);
}

ExperienceFlags tier_flag_from_probability(std::uint16_t winProbability) {
    if (winProbability >= 75)
        return ExperienceFlagWinningTier;
    if (winProbability <= 25)
        return ExperienceFlagLosingTier;
    return ExperienceFlagNone;
}

void log_learning_skip(const char* reason, const ExperienceSample& sample,
                       const ExperienceEntry* existing) {
    if constexpr (EnableLearningSkipLogging)
    {
        cerr << "info string learning skip reason=" << reason << " depth=" << int(sample.depth)
             << " selDepth=" << int(sample.selDepth) << " score=" << sample.score
             << " stability=" << int(sample.stability) << " nodes=" << sample.nodes
             << " existingSamples=" << (existing ? existing->sampleCount : 0) << endl;
    }
}


std::uint16_t compute_confidence(const ExperienceEntry& entry) {
    if (entry.flags & ExperienceFlagMate)
        return std::numeric_limits<std::uint16_t>::max();

    const double winFactor       = clamp01(entry.winProbability / 100.0);
    const double depthFactor     = clamp01(static_cast<double>(entry.sustainedDepth) / DepthNormalizer);
    const double stabilityFactor = clamp01(entry.stability / 100.0);
    const double sampleFactor    = entry.sampleCount > 0
                                    ? clamp01(std::log1p(entry.sampleCount) / SampleNormalizer)
                                    : 0.0;

    const double confidence = 0.4 * winFactor + 0.3 * depthFactor + 0.2 * stabilityFactor
                            + 0.1 * sampleFactor;
    return clamp_fraction_to_u16(confidence);
}

std::uint16_t compute_novelty(const ExperienceEntry& entry, std::uint32_t timestamp) {
    const double scarcity = entry.sampleCount > 0
                              ? clamp01(1.0 - (std::log1p(entry.sampleCount) / SampleNormalizer))
                              : 1.0;
    const std::uint32_t ageSeconds = timestamp > entry.lastUpdated ? timestamp - entry.lastUpdated : 0U;
    const double ageFactor         = clamp01(ageSeconds / NoveltyAgeNormalizer);

    const double novelty = 0.6 * scarcity + 0.4 * ageFactor;
    return clamp_fraction_to_u16(novelty);
}

ExperienceEntry make_entry_from_sample(const ExperienceSample& sample, std::uint32_t timestamp) {
    ExperienceEntry entry{};
    entry.move           = sample.move;
    entry.score          = sample.score;
    entry.lastScore      = sample.score;
    entry.depth          = sample.depth;
    entry.selDepth       = sample.selDepth;
    entry.sustainedDepth = sample.depth;
    entry.winProbability = sample.winProbability;
    entry.sampleCount    = 1;
    entry.stability      = sample.stability;
    entry.flags          = sample.flags;
    entry.trend          = 0;
    entry.totalNodes     = std::min<std::uint32_t>(sample.nodes, std::numeric_limits<std::uint32_t>::max());
    entry.lastUpdated    = timestamp;
    entry.scoreSum       = sample.score;
    entry.scoreSqSum     = static_cast<int64_t>(sample.score) * static_cast<int64_t>(sample.score);

    const bool mateScore = is_forced_mate(entry.score);
    entry.winProbability = LearningData::normalize_probability(entry.winProbability, entry.stability,
                                                               entry.score, mateScore);
    if (!mateScore && entry.sampleCount < SmallSampleSmoothingThreshold)
    {
        const double smoothingWeight =
          static_cast<double>(entry.sampleCount) / SmallSampleSmoothingThreshold;
        const double smoothed = 50.0
                               + (static_cast<double>(entry.winProbability) - 50.0) * smoothingWeight;
        entry.winProbability =
          static_cast<std::uint16_t>(std::lround(std::clamp(smoothed, 10.0, 90.0)));
    }
    entry.confidence = compute_confidence(entry);
    entry.novelty    = compute_novelty(entry, timestamp);
    return entry;
}

void integrate_sample(ExperienceEntry& entry, const ExperienceSample& sample, std::uint32_t timestamp) {
    const std::uint16_t previousCount = std::max<std::uint16_t>(1U, entry.sampleCount);
    const std::uint16_t newCount =
      static_cast<std::uint16_t>(std::min<std::uint32_t>(previousCount + 1U,
                                                         std::numeric_limits<std::uint16_t>::max()));

    entry.sampleCount = newCount;
    entry.scoreSum += sample.score;
    entry.scoreSqSum += static_cast<int64_t>(sample.score) * static_cast<int64_t>(sample.score);

    const auto meanScore = static_cast<double>(entry.scoreSum) / static_cast<double>(entry.sampleCount);
    const auto clampedMean = std::clamp(static_cast<int64_t>(std::llround(meanScore)),
                                        static_cast<int64_t>(-VALUE_INFINITE),
                                        static_cast<int64_t>(VALUE_INFINITE));
    entry.score     = static_cast<Value>(clampedMean);
    entry.lastScore = sample.score;
    entry.trend     = static_cast<std::int16_t>(std::clamp<int>(sample.score - entry.score, -1024, 1023));

    entry.depth          = std::max(entry.depth, sample.depth);
    entry.selDepth       = std::max(entry.selDepth, sample.selDepth);
    entry.sustainedDepth = entry.sustainedDepth == 0 ? sample.depth
                                                     : std::min(entry.sustainedDepth, sample.depth);

    const double winAccumulator =
      static_cast<double>(entry.winProbability) * (previousCount - 1) + sample.winProbability;
    entry.winProbability =
      static_cast<std::uint16_t>(std::lround(clamp01(winAccumulator / newCount) * 100.0));

    const double stabilityAccumulator =
      static_cast<double>(entry.stability) * (previousCount - 1) + sample.stability;
    entry.stability =
      static_cast<std::uint16_t>(std::lround(clamp01(stabilityAccumulator / newCount) * 100.0));

    entry.totalNodes = std::min<std::uint32_t>(
      static_cast<std::uint64_t>(entry.totalNodes) + sample.nodes, std::numeric_limits<std::uint32_t>::max());

    entry.flags |= sample.flags;
    entry.lastUpdated = timestamp;

    const bool entryMate = is_forced_mate(entry.score);
    entry.winProbability =
      LearningData::normalize_probability(entry.winProbability, entry.stability, entry.score, entryMate);

    if (!entryMate && entry.sampleCount < SmallSampleSmoothingThreshold)
    {
        const double smoothingWeight =
          static_cast<double>(entry.sampleCount) / SmallSampleSmoothingThreshold;
        const double smoothed = 50.0
                               + (static_cast<double>(entry.winProbability) - 50.0) * smoothingWeight;
        entry.winProbability =
          static_cast<std::uint16_t>(std::lround(std::clamp(smoothed, 10.0, 90.0)));
    }

    entry.confidence = compute_confidence(entry);
    entry.novelty    = compute_novelty(entry, timestamp);
}

ExperienceEntry preview_update(const ExperienceEntry& entry, const ExperienceSample& sample,
                                std::uint32_t timestamp) {
    ExperienceEntry copy = entry;
    integrate_sample(copy, sample, timestamp);
    return copy;
}

bool passes_quality_gates(const ExperienceSample& sample, const ExperienceEntry* existing) {
    if (sample.move == Move::none())
    {
        log_learning_skip("no-move", sample, existing);
        return false;
    }

    if (sample.score == VALUE_NONE)
    {
        log_learning_skip("missing-score", sample, existing);
        return false;
    }

    const bool isMateScore      = is_forced_mate(sample.score);
    const bool isInitialSeed    = sample.depth == 0 && sample.score == VALUE_ZERO;
    const bool shallowSelDepth  = sample.depth > 0 &&
                                 sample.selDepth + SelDepthSlack < sample.depth;

    if (shallowSelDepth)
    {
        log_learning_skip("selDepth-too-low", sample, existing);
        return false;
    }

    if (!isMateScore && std::abs(sample.score) > MaxNonMateScoreMagnitude)
    {
        log_learning_skip("score-outlier", sample, existing);
        return false;
    }

    if (sample.flags & ExperienceFlagMate)
        return true;

    if (isInitialSeed)
        return true;

    if (sample.stability < MinStabilityExisting)
    {
        log_learning_skip("instability", sample, existing);
        return false;
    }

    if (!existing)
    {
        if (sample.depth < MinDepthNewEntry)
        {
            log_learning_skip("depth-too-shallow", sample, existing);
            return false;
        }
        if (sample.stability < MinStabilityNewEntry)
        {
            log_learning_skip("new-entry-unstable", sample, existing);
            return false;
        }
        if (sample.winProbability < 35 && sample.depth < MinDepthNewEntry + 4)
        {
            log_learning_skip("low-probability", sample, existing);
            return false;
        }
        return true;
    }

    if (sample.depth + DepthRegressionAllowance < existing->depth)
    {
        log_learning_skip("depth-regression", sample, existing);
        return false;
    }

    if (sample.depth < MinDepthExistingEntry && sample.stability < MinStabilityExisting)
    {
        log_learning_skip("existing-depth-unstable", sample, existing);
        return false;
    }

    if (!isMateScore && existing && existing->score != VALUE_NONE)
    {
        const auto scoreJump = std::abs(sample.score - existing->score);
        if (scoreJump > MaxScoreJumpForUpdate && sample.stability < 70)
        {
            log_learning_skip("score-jump", sample, existing);
            return false;
        }
    }

    return true;
}

}  // namespace

LearningData::LearningData() :
    isPaused(false),
    isReadOnly(false),
    needPersisting(false),
    learningMode(LearningMode::Standard) {}

LearningData::~LearningData() { clear(); }

std::uint16_t LearningData::normalize_probability(std::uint16_t rawProbability,
                                                  std::uint16_t stability,
                                                  Value         evaluation,
                                                  bool          isMateScore) {
    if (isMateScore)
        return 100;

    if (evaluation == VALUE_NONE)
        evaluation = VALUE_ZERO;

    const double stabilityFactor = clamp01(static_cast<double>(stability) / 100.0);
    const double centered        = static_cast<double>(rawProbability) - 50.0;
    const double evalMagnitude   = std::min(400.0, std::abs(static_cast<double>(evaluation)));
    const double swingLimit      = std::min(40.0, evalMagnitude / 5.0);
    double       adjusted        = centered * stabilityFactor;
    adjusted                     = std::clamp(adjusted, -swingLimit, swingLimit);
    const double bounded         = std::clamp(50.0 + adjusted, 10.0, 90.0);

    return static_cast<std::uint16_t>(std::lround(bounded));
}

void LearningData::clear() {
    table.clear();
    records.clear();
    needPersisting = false;
}

bool LearningData::load(const string& filename) {
    ifstream in(filename, ios::in | ios::binary);

    if (!in.is_open())
        return false;

    ExperienceFileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));

    const bool hasHeader = in && header.magic == ExperienceMagic && header.version == ExperienceVersion
                         && header.entrySize == sizeof(PersistedExperienceEntry);

    if (!hasHeader)
        in.clear(), in.seekg(0, ios::beg);

    const auto nowStamp = current_wallclock_seconds();

    if (hasHeader)
    {
        while (true)
        {
            PersistedExperienceEntry persisted{};
            in.read(reinterpret_cast<char*>(&persisted), sizeof(persisted));
            if (!in)
                break;

            if (persisted.entry.move == Move::none())
                continue;

            if (persisted.entry.sampleCount == 0)
                persisted.entry.sampleCount = 1;

            const bool mateScore = is_forced_mate(persisted.entry.score);
            persisted.entry.winProbability = normalize_probability(persisted.entry.winProbability,
                                                                   persisted.entry.stability,
                                                                   persisted.entry.score, mateScore);
            if (!mateScore && persisted.entry.sampleCount < SmallSampleSmoothingThreshold)
            {
                const double smoothingWeight =
                  static_cast<double>(persisted.entry.sampleCount) / SmallSampleSmoothingThreshold;
                const double smoothed = 50.0
                                       + (static_cast<double>(persisted.entry.winProbability) - 50.0)
                                           * smoothingWeight;
                persisted.entry.winProbability =
                  static_cast<std::uint16_t>(std::lround(std::clamp(smoothed, 10.0, 90.0)));
            }

            persisted.entry.confidence = compute_confidence(persisted.entry);
            persisted.entry.novelty    = compute_novelty(persisted.entry, nowStamp);

            records.push_back(persisted);
            table.emplace(records.back().key, &records.back().entry);
        }

        return true;
    }

    vector<char> buffer((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    if (buffer.empty())
        return true;

    if (buffer.size() % sizeof(LegacyPersistedLearningMove) != 0)
    {
        cerr << "info string The file <" << filename << "> contains an invalid legacy experience format" << endl;
        return false;
    }

    const auto* legacy = reinterpret_cast<const LegacyPersistedLearningMove*>(buffer.data());
    const size_t count = buffer.size() / sizeof(LegacyPersistedLearningMove);

    for (size_t i = 0; i < count; ++i)
    {
        ExperienceSample sample{};
        sample.move           = legacy[i].learningMove.move;
        sample.score          = legacy[i].learningMove.score;
        sample.previousScore  = legacy[i].learningMove.score;
        sample.depth          = legacy[i].learningMove.depth;
        sample.selDepth       = legacy[i].learningMove.depth;
        sample.winProbability = static_cast<std::uint16_t>(std::clamp(legacy[i].learningMove.performance, 0, 100));
        sample.stability      = 90;
        sample.flags          = tier_flag_from_probability(sample.winProbability);
        if (is_forced_mate(sample.score))
            sample.flags |= ExperienceFlagMate;

        upsert_entry(legacy[i].key, sample, learningMode == LearningMode::Self);
    }

    return true;
}

void LearningData::upsert_entry(Key key, const ExperienceSample& sample, bool) {
    auto [first, second] = table.equal_range(key);
    auto                  iter = std::find_if(first, second, [&sample](const auto& kvp) {
        return kvp.second->move == sample.move;
    });

    const auto timestamp = current_wallclock_seconds();

    if (iter == second)
    {
        records.emplace_back();
        auto& rec = records.back();
        rec.key   = key;
        rec.entry = make_entry_from_sample(sample, timestamp);
        table.emplace(key, &rec.entry);
    }
    else
    {
        integrate_sample(*iter->second, sample, timestamp);
    }

    needPersisting = true;
}

void LearningData::add_new_learning(Key key, const ExperienceSample& sample) {
    auto [first, second] = table.equal_range(key);
    ExperienceEntry* existing = nullptr;
    for (auto it = first; it != second; ++it)
    {
        if (it->second->move == sample.move)
        {
            existing = it->second;
            break;
        }
    }

    if (!passes_quality_gates(sample, existing))
        return;

    const auto timestamp = current_wallclock_seconds();

    if (!existing)
    {
        ExperienceEntry preview = make_entry_from_sample(sample, timestamp);
        if (!(sample.flags & ExperienceFlagMate) && preview.confidence < MinConfidenceNew)
            return;

        records.emplace_back();
        auto& rec = records.back();
        rec.key   = key;
        rec.entry = std::move(preview);
        table.emplace(key, &rec.entry);
        needPersisting = true;
        return;
    }

    ExperienceEntry preview = preview_update(*existing, sample, timestamp);
    if (!(sample.flags & ExperienceFlagMate))
    {
        if (preview.confidence < MinConfidenceExisting && preview.confidence < existing->confidence)
            return;
    }

    *existing    = std::move(preview);
    needPersisting = true;
}

void LearningData::init(Brainlearn::OptionsMap& o) {
    OptionsMap& options = o;
    clear();
    needPersisting = false;
    learningMode =
      identify_learning_mode(static_cast<bool>(options["Self Q-learning"]) ? "Self" : "Standard");

    load(Util::map_path("experience.exp"));

    vector<string> slaveFiles;

    string slaveFile = Util::map_path("experience_new.exp");
    if (load(slaveFile))
        slaveFiles.push_back(slaveFile);

    int i = 0;
    while (true)
    {
        slaveFile = Util::map_path("experience" + to_string(i) + ".exp");
        if (const bool loaded = load(slaveFile); !loaded)
            break;

        slaveFiles.push_back(slaveFile);
        ++i;
    }

    if (!slaveFiles.empty())
        persist(options);

    for (const string& fn : slaveFiles)
        remove(fn.c_str());
}

void LearningData::persist(const Brainlearn::OptionsMap& o) {
    const OptionsMap& options = o;
    if (table.empty() || !needPersisting)
        return;

    if (isReadOnly)
    {
        assert(false);
        return;
    }

    string experienceFilename;
    string tempExperienceFilename;

    if (static_cast<bool>(options["Concurrent Experience"]))
    {
        static string uniqueStr;

        if (uniqueStr.empty())
        {
            PRNG prng(now());

            stringstream ss;
            ss << hex << prng.rand<uint64_t>();

            uniqueStr = ss.str();
        }

        experienceFilename     = Util::map_path("experience-" + uniqueStr + ".exp");
        tempExperienceFilename = Util::map_path("experience_new-" + uniqueStr + ".exp");
    }
    else
    {
        experienceFilename     = Util::map_path("experience.exp");
        tempExperienceFilename = Util::map_path("experience_new.exp");
    }

    ofstream outputFile(tempExperienceFilename, ofstream::trunc | ofstream::binary);
    if (!outputFile)
    {
        cerr << "info string Failed to open <" << tempExperienceFilename << "> for writing experience" << endl;
        return;
    }

    std::uint32_t activeCount = 0;
    for (const auto& record : records)
        if (record.entry.move != Move::none())
            ++activeCount;

    const ExperienceFileHeader header{ExperienceMagic, ExperienceVersion,
                                      static_cast<std::uint16_t>(sizeof(PersistedExperienceEntry)),
                                      activeCount};
    outputFile.write(reinterpret_cast<const char*>(&header), sizeof(header));

    for (const auto& record : records)
    {
        if (record.entry.move == Move::none())
            continue;
        outputFile.write(reinterpret_cast<const char*>(&record), sizeof(record));
    }
    outputFile.close();

    remove(experienceFilename.c_str());
    rename(tempExperienceFilename.c_str(), experienceFilename.c_str());

    needPersisting = false;
}

void LearningData::quick_reset_exp() {
    cout << "Recomputing win probabilities for experience entries" << endl;

    const auto nowStamp = current_wallclock_seconds();

    size_t idx = 0;
    for (auto& record : records)
    {
        auto& entry = record.entry;
        if (entry.move == Move::none())
            continue;

        ++idx;
        const auto oldProb     = entry.winProbability;
        const bool isMateScore = is_decisive(entry.score);
        const auto rawProb     = isMateScore ? 100
                                             : static_cast<std::uint16_t>(
                                                 WDLModel::get_win_probability(entry.score, entry.depth));
        entry.winProbability =
          LearningData::normalize_probability(rawProb, entry.stability, entry.score, isMateScore);
        if (!isMateScore && entry.sampleCount < SmallSampleSmoothingThreshold)
        {
            const double smoothingWeight =
              static_cast<double>(entry.sampleCount) / SmallSampleSmoothingThreshold;
            const double smoothed = 50.0
                                   + (static_cast<double>(entry.winProbability) - 50.0) * smoothingWeight;
            entry.winProbability =
              static_cast<std::uint16_t>(std::lround(std::clamp(smoothed, 10.0, 90.0)));
        }
        entry.confidence = compute_confidence(entry);
        entry.novelty    = compute_novelty(entry, nowStamp);

        cout << "Entry " << idx << ": move=" << UCIEngine::move(entry.move, false) << " depth="
             << entry.depth << " score=" << entry.score << " oldWinProb=" << oldProb
             << " newWinProb=" << entry.winProbability << endl;
    }

    needPersisting = true;
}

void LearningData::set_learning_mode(Brainlearn::OptionsMap& options, const string& lm) {
    LearningMode newLearningMode = identify_learning_mode(lm);
    if (newLearningMode == learningMode)
        return;

    init(options);
}

LearningMode LearningData::learning_mode() const { return learningMode; }

void LearningData::pause() { isPaused = true; }

void LearningData::resume() { isPaused = false; }

int LearningData::probeByMaxDepthAndScore(Key key, const ExperienceEntry*& entry) {
    auto range = table.equal_range(key);
    if (range.first == range.second)
    {
        entry = nullptr;
        return 0;
    }

    const ExperienceEntry* best = nullptr;
    for (auto it = range.first; it != range.second; ++it)
    {
        const auto* candidate = it->second;
        if (candidate->move == Move::none())
            continue;

        if (!best || candidate->confidence > best->confidence
            || (candidate->confidence == best->confidence && candidate->winProbability > best->winProbability)
            || (candidate->confidence == best->confidence && candidate->winProbability == best->winProbability
                && candidate->score > best->score))
        {
            best = candidate;
        }
    }

    entry = best;
    return static_cast<int>(std::distance(range.first, range.second));
}

const ExperienceEntry* LearningData::probe_move(Key key, Move move) {
    auto range = table.equal_range(key);

    if (range.first == range.second)
        return nullptr;

    const auto itr = std::find_if(range.first, range.second, [move](const auto& p) {
        return p.second->move == move;
    });

    if (itr == range.second)
        return nullptr;

    return itr->second;
}

vector<ExperienceEntry*> LearningData::probe(Key key) {
    vector<ExperienceEntry*> result;
    auto                     range = table.equal_range(key);
    for (auto it = range.first; it != range.second; ++it)
    {
        if (it->second->move != Move::none())
            result.push_back(it->second);
    }

    return result;
}

void LearningData::sortLearningMoves(vector<ExperienceEntry*>& entries) {
    sort(entries.begin(), entries.end(), [](const ExperienceEntry* a, const ExperienceEntry* b) {
        if (a->confidence != b->confidence)
            return a->confidence > b->confidence;
        if (a->winProbability != b->winProbability)
            return a->winProbability > b->winProbability;
        if (a->score != b->score)
            return a->score > b->score;
        return a->depth > b->depth;
    });
}

void LearningData::show_exp(const Position& pos) {
    sync_cout << pos << endl;
    cout << "Experience: ";
    vector<ExperienceEntry*> entries = LD.probe(pos.key());
    if (entries.empty())
    {
        cout << "No experience data found for this position" << sync_endl;
        return;
    }

    sortLearningMoves(entries);

    cout << endl;
    for (const auto& entry : entries)
    {
        cout << "move: " << UCIEngine::move(entry->move, pos.is_chess960())
             << " depth: " << entry->depth << " selDepth: " << entry->selDepth
             << " eval: " << entry->score << " winProb: " << entry->winProbability
             << "% confidence: " << entry->confidence << " stability: " << entry->stability
             << " samples: " << entry->sampleCount << " novelty: " << entry->novelty << endl;
    }
    cout << sync_endl;
}
