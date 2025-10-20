#ifndef LEARN_H_INCLUDED
#define LEARN_H_INCLUDED

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>
#include "../types.h"
#include "../ucioption.h"
#include "../position.h"

enum class LearningMode {
    Off      = 1,
    Standard = 2,
    Self     = 3,
};

enum ExperienceFlags : std::uint16_t {
    ExperienceFlagNone        = 0,
    ExperienceFlagMate        = 1 << 0,
    ExperienceFlagWinningTier = 1 << 1,
    ExperienceFlagLosingTier  = 1 << 2,
};

struct ExperienceEntry {
    Brainlearn::Move  move        = Brainlearn::Move::none();
    Brainlearn::Value score       = Brainlearn::VALUE_NONE;
    Brainlearn::Value lastScore   = Brainlearn::VALUE_NONE;
    Brainlearn::Depth depth       = 0;
    Brainlearn::Depth selDepth    = 0;
    Brainlearn::Depth sustainedDepth = 0;
    std::uint16_t     winProbability = 0;
    std::uint16_t     confidence  = 0;
    std::uint16_t     sampleCount = 0;
    std::uint16_t     stability   = 0;
    std::uint16_t     novelty     = 0;
    std::uint16_t     flags       = ExperienceFlagNone;
    std::int16_t      trend       = 0;
    std::uint16_t     reserved    = 0;
    std::uint32_t     totalNodes  = 0;
    std::uint32_t     lastUpdated = 0;
    std::int64_t      scoreSum    = 0;
    std::int64_t      scoreSqSum  = 0;
};

struct ExperienceSample {
    Brainlearn::Move  move           = Brainlearn::Move::none();
    Brainlearn::Value score          = Brainlearn::VALUE_NONE;
    Brainlearn::Value previousScore  = Brainlearn::VALUE_NONE;
    Brainlearn::Depth depth          = 0;
    Brainlearn::Depth selDepth       = 0;
    std::uint16_t     winProbability = 0;
    std::uint16_t     stability      = 0;
    std::uint16_t     flags          = ExperienceFlagNone;
    std::uint32_t     nodes          = 0;
};

struct PersistedExperienceEntry {
    Brainlearn::Key key{};
    ExperienceEntry entry;
};

struct ExperienceFileHeader {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t entrySize;
    std::uint32_t count;
};

struct QLearningSample {
    Brainlearn::Key key{};
    ExperienceSample sample;
    int              materialClamp = 0;
};

class LearningData {
    bool         isPaused;
    bool         isReadOnly;
    bool         needPersisting;
    LearningMode learningMode;

    std::unordered_multimap<Brainlearn::Key, ExperienceEntry*> table;
    std::deque<PersistedExperienceEntry>                       records;

    bool load(const std::string& filename);
    void upsert_entry(Brainlearn::Key key, const ExperienceSample& sample, bool qLearning);

   public:
    LearningData();
    ~LearningData();

    void               pause();
    void               resume();
    [[nodiscard]] bool is_paused() const { return isPaused; };

    void quick_reset_exp();
    void set_learning_mode(Brainlearn::OptionsMap& options, const std::string& lm);
    [[nodiscard]] LearningMode learning_mode() const;
    [[nodiscard]] bool         is_enabled() const { return learningMode != LearningMode::Off; }

    void               set_readonly(bool ro) { isReadOnly = ro; }
    [[nodiscard]] bool is_readonly() const { return isReadOnly; }

    void clear();
    void init(Brainlearn::OptionsMap& o);
    void persist(const Brainlearn::OptionsMap& o);

    void add_new_learning(Brainlearn::Key key, const ExperienceSample& sample);

    int                         probeByMaxDepthAndScore(Brainlearn::Key key,
                                                        const ExperienceEntry*& entry);
    const ExperienceEntry*      probe_move(Brainlearn::Key key, Brainlearn::Move move);
    std::vector<ExperienceEntry*> probe(Brainlearn::Key key);
    static void                   sortLearningMoves(std::vector<ExperienceEntry*>& entries);
    static void                   show_exp(const Brainlearn::Position& pos);

    static std::uint16_t normalize_probability(std::uint16_t rawProbability,
                                               std::uint16_t stability,
                                               Brainlearn::Value evaluation,
                                               bool isMateScore);
};

extern LearningData LD;

#endif  // #ifndef LEARN_H_INCLUDED
