#pragma once
#include <algorithm>
#include <cmath>

// Timing for frame generation: which moment of the video to show at each
// monitor refresh. All times are seconds on the same clock.

// Turns jittery events that really happen at a fixed rate (USB frames, monitor
// refreshes) into an even timeline.
class SteadyClock {
public:
    void Reset(double period) {
        nominal_ = period_ = period;
        started_ = false;
    }
    double Tick(double now) {
        if (!started_ || std::abs(now - time_) > std::max(period_ * 8, 0.1)) {
            started_ = true;
            return time_ = now;
        }
        const double steps = std::max(1.0, std::round((now - time_) / period_));  // > 1 = some were missed
        const double expected = time_ + steps * period_, error = now - expected;
        time_ = expected + error * 0.08;
        period_ = std::clamp(period_ + error / steps * 0.003, nominal_ * 0.97, nominal_ * 1.03);
        return time_;
    }
    double Period() const { return period_; }

private:
    double nominal_ = 1.0 / 60, period_ = 1.0 / 60, time_ = 0;
    bool started_ = false;
};

// Games often run slower than the 60 Hz signal they're sent in: a 30 fps game
// shows every picture twice. Only new pictures count here, so such a game is
// smoothed from its real frame rate.
class FramePacer {
public:
    void ResetSource(double period) {
        source_.Reset(period);
        lastNew_ = -1;
        steps_ = 1;
        for (int& s : history_) s = 1;
    }
    void ResetOutput(double period) {
        output_.Reset(period);
        delay_ = TargetDelay();
    }

    // A frame came in. Returns its place on the timeline.
    double OnFrame(double now, bool duplicate) {
        const double t = source_.Tick(now);
        if (duplicate) return t;
        if (lastNew_ >= 0) {
            const int steps = int(std::lround((t - lastNew_) / source_.Period()));
            if (steps >= 1 && steps <= kMaxSteps) {  // longer = a pause, not a frame rate
                history_[next_] = steps;
                next_ = (next_ + 1) % kHistory;
                int sorted[kHistory];
                std::copy(history_, history_ + kHistory, sorted);
                std::sort(sorted, sorted + kHistory);
                steps_ = sorted[kHistory * 2 / 3];
            }
        }
        lastNew_ = t;
        return t;
    }

    // The monitor is ready for another picture. Returns the moment to show.
    double OnRefresh(double now) {
        const double before = output_.Period(), t = output_.Tick(now);
        // Ease into a new delay by playing up to 10% slow or fast.
        const double step = before * 0.1;
        delay_ += std::clamp(TargetDelay() - delay_, -step, step);
        return t - delay_;
    }

    // Extra time between a frame arriving and it being needed.
    void SetSlack(double seconds) { slack_ = seconds; }

    double ContentPeriod() const { return source_.Period() * steps_; }  // between new pictures
    double OutputPeriod() const { return output_.Period(); }
    double Delay() const { return delay_; }

private:
    // In-between frames need the next real one first, so the picture has to
    // trail by one of them, plus a little for USB jitter.
    double TargetDelay() const { return ContentPeriod() + 0.002 + slack_; }

    static constexpr int kHistory = 12, kMaxSteps = 4;
    SteadyClock source_, output_;
    double lastNew_ = -1, delay_ = 0, slack_ = 0;
    int history_[kHistory] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, next_ = 0, steps_ = 1;
};
