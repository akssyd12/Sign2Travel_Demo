package sign2travel.sign2travel_backend.repository;

import org.springframework.data.jpa.repository.JpaRepository;
import sign2travel.sign2travel_backend.domain.translation.TranslationLog;

public interface TranslationLogRepository extends JpaRepository<TranslationLog, Long> {
}
