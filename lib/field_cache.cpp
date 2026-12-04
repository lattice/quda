#include <field_cache.h>
#include <color_spinor_field.h>

namespace quda {

  namespace {
    /**
       @brief Set Nvec_actual on a (cached) temporary, including its even / odd
       sub-fields, since these are created with the value from when the
       cached field was first allocated and would otherwise be stale
       (e.g., if the cached field is being reused with a smaller tile).
    */
    void set_nvec_actual(ColorSpinorField &f, int n)
    {
      f.Nvec_actual(n);
      if (f.SiteSubset() == QUDA_FULL_SITE_SUBSET) {
        f.Even().Nvec_actual(n);
        f.Odd().Nvec_actual(n);
      }
    }
  } // namespace

  template <typename T> std::map<FieldKey<T>, std::stack<T>> FieldTmp<T>::cache;

  template <typename T> FieldTmp<T>::FieldTmp(const T &a) : key(FieldKey(a))
  {
    auto it = cache.find(key);

    if (it != cache.end() && it->second.size()) { // found an entry
      tmp = std::move(it->second.top());
      it->second.pop(); // pop the defunct object
    } else { // no entry found, we must allocate a new field
      typename T::param_type param(a);
      param.create = QUDA_ZERO_FIELD_CREATE;
      tmp = T(param);
    }

    // ensure meta data matches on the produced temporary
    if constexpr (std::is_same_v<T, ColorSpinorField>) {
      tmp.GammaBasis(a.GammaBasis());
      set_nvec_actual(tmp, a.Nvec_actual());
    }
  }

  template <typename T> FieldTmp<T>::FieldTmp(const FieldKey<T> &key, const typename T::param_type &param) : key(key)
  {
    auto it = cache.find(key);

    if (it != cache.end() && it->second.size()) { // found an entry
      tmp = std::move(it->second.top());
      it->second.pop(); // pop the defunct object
    } else {            // no entry found, we must allocate a new field
      tmp = T(param);
    }
  }

  template <typename T> FieldTmp<T>::FieldTmp(typename T::param_type param)
  {
    auto create = param.create;
    param.create = QUDA_REFERENCE_FIELD_CREATE;
    key = FieldKey(T(param), create == QUDA_REFERENCE_FIELD_CREATE);

    auto it = cache.find(key);
    if (it != cache.end() && it->second.size()) { // found an entry
      tmp = std::move(it->second.top());
      it->second.pop(); // pop the defunct object
      if (create == QUDA_REFERENCE_FIELD_CREATE) tmp.set_data(param.v, param.mem_type);
    } else {            // no entry found, we must allocate a new field
      param.create = create;
      tmp = T(param);
    }

    // ensure meta data matches on the produced temporary
    if constexpr (std::is_same_v<T, ColorSpinorField>) {
      tmp.GammaBasis(param.gammaBasis);
      set_nvec_actual(tmp, param.nVec_actual);
    }
  }

  template <typename T> FieldTmp<T>::~FieldTmp()
  {
    // don't cache the field if it's empty (e.g., has been moved)
    if (tmp.Bytes() == 0) return;
    cache[key].push(std::move(tmp));
  }

  template <typename T> void FieldTmp<T>::destroy()
  {
    cache.clear();
  }

  template class FieldTmp<ColorSpinorField>;
}
