"""Use RGB-grid X only when the legacy predictor exceeds its existing tolerance."""
import numpy as np
from source_grid_x_anchor import SourceGridXAnchor
from source_x_bound import grid_group_xy


class DisagreementGridXAnchor(SourceGridXAnchor):
    disagreement_threshold_m = .008

    def group_xy(self,column,start,count):
        original=self.original(column,start,count)
        if not (1<=column<=4 and 0<=start<20 and count==5 and start+count<=20):
            return original
        indices=list(range((column-1)*20+start,(column-1)*20+start+count))
        confidence=float(np.min(self.probability[indices]))
        if confidence<.95:
            return original
        grid=grid_group_xy(self.endpoints,column,start,count,.0088333333333333)
        delta=float(grid[0]-original[0])
        if abs(delta)<=self.disagreement_threshold_m:
            return original
        result=np.asarray(original,dtype=float).copy()
        result[0]=grid[0]
        key=(column,start,count)
        if key not in self.seen:
            self.seen.add(key)
            self.emit({
                "event":"replace_source_x_after_predictor_disagreement",
                "column":int(column),"start":int(start),"count":int(count),
                "original_xy":np.asarray(original).tolist(),
                "grid_xy":grid.tolist(),"replaced_x":float(result[0]),
                "predictor_disagreement_m":delta,
                "disagreement_threshold_m":self.disagreement_threshold_m,
                "retained_x_bound_m":.008,"minimum_probability":confidence,
                "input_contract":"Two public RGB-derived source predictions and source occupancy only",
            })
        return result
